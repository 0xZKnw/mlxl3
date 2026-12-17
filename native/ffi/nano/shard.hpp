#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Each shard holds the 512 expert pairs for one physical mixer layer.
// Use the very same file that Rust inspected, even across a concurrent rename.
// Only the header and MCG markers are read through this mapping.
static size_t readShard(int fd, int layer, Expert *experts) {
    @autoreleasepool {
        struct stat st {};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 16 || st.st_size > UINT32_MAX) {
            throw std::runtime_error("Invalid EXL3 expert shard size");
        }
        const size_t size = st.st_size, page = getpagesize();
        const size_t length = (size + page - 1) / page * page;
        void *ptr = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) throw std::runtime_error("Cannot map EXL3 expert shard");
        auto unmap = [length](void *p) { munmap(p, length); };
        std::unique_ptr<void, decltype(unmap)> mapping(ptr, unmap);
        const auto *bytes = static_cast<const uint8_t *>(ptr);
        uint64_t header;
        std::memcpy(&header, bytes, 8);
        if (header == 0 || header > size - 8 || header > (8u << 20) || header % 8)
            throw std::runtime_error("Invalid safetensors header size");
        const size_t base = 8 + header;
        NSData *json = [NSData dataWithBytes:bytes + 8 length:header];
        NSDictionary *items = [NSJSONSerialization JSONObjectWithData:json options:0 error:nullptr];
        if (![items isKindOfClass:NSDictionary.class] || items.count != 4096 + (items[@"__metadata__"] != nil))
            throw std::runtime_error("Expected 4096 tensors in EXL3 expert shard");

        std::vector<std::pair<uint32_t, uint32_t>> spans;
        spans.reserve(4096);
        auto tensor = [&](NSString *key, NSString *dtype, NSArray *shape, size_t count) -> uint32_t {
            NSDictionary *desc = items[key];
            if (![desc isKindOfClass:NSDictionary.class] || ![desc[@"dtype"] isEqual:dtype] ||
                ![desc[@"shape"] isEqual:shape])
                throw std::runtime_error(std::string("Invalid EXL3 tensor ") + key.UTF8String);
            NSArray *offsets = desc[@"data_offsets"];
            if (![offsets isKindOfClass:NSArray.class] || offsets.count != 2 ||
                ![offsets[0] isKindOfClass:NSNumber.class] || ![offsets[1] isKindOfClass:NSNumber.class])
                throw std::runtime_error("Invalid EXL3 tensor offsets");
            const uint64_t start = [offsets[0] unsignedLongLongValue];
            const uint64_t end = [offsets[1] unsignedLongLongValue];
            if (start > end || end > size - base || end - start != count || start % (count==4 ? 4 : 8) ||
                [offsets[0] doubleValue] != start || [offsets[1] doubleValue] != end)
                throw std::runtime_error(std::string("Invalid EXL3 byte span for ") + key.UTF8String);
            spans.emplace_back(start, end);
            return base + start;
        };
        for (int i = 0; i < 512; ++i) {
            NSString *prefix = [NSString stringWithFormat:@"layers.%d.experts.%d.", layer, i];
            auto key = [&](NSString *name) { return [prefix stringByAppendingString:name]; };
            for (NSString *marker in @[@"w1.mcg", @"w2.mcg"]) {
                uint32_t multiplier;
                std::memcpy(&multiplier, bytes + tensor(key(marker), @"I32", @[], 4), 4);
                if (multiplier != 0xcbac1fedu) throw std::runtime_error("Unexpected EXL3 MCG multiplier");
            }
            NSDictionary *down = items[key(@"w2.trellis")];
            const uint32_t k = [down isKindOfClass:NSDictionary.class] &&
                               [down[@"shape"] isEqual:@[@256, @48, @16]] ? 1 : 2;
            experts[i] = {
                tensor(key(@"w1.trellis"), @"I16", @[@48, @256, @32], 48 * 256 * 32 * 2),
                tensor(key(@"w2.trellis"), @"I16", @[@256, @48, @(16 * k)], 256 * 48 * 16 * k * 2),
                tensor(key(@"w1.suh"), @"F16", @[@768], 768 * 2),
                tensor(key(@"w1.svh"), @"F16", @[@4096], 4096 * 2),
                tensor(key(@"w2.suh"), @"F16", @[@4096], 4096 * 2),
                tensor(key(@"w2.svh"), @"F16", @[@768], 768 * 2),
                k, 0,
            };
        }
        std::sort(spans.begin(), spans.end());
        size_t cursor = 0;
        for (auto [start, end] : spans) {
            if (start != cursor) throw std::runtime_error("Gap or overlap in EXL3 expert shard");
            cursor = end;
        }
        if (cursor != size - base) throw std::runtime_error("Trailing data in EXL3 expert shard");
        return length;
    }
}
