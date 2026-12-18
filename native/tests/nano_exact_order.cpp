// SPDX-License-Identifier: GPL-3.0-or-later
#include "nano/exact_order.hpp"
#include <assert.h>

static void checkEnd(uint32_t begin, uint32_t count) {
    uint32_t end=0;
    bool ok=nano::paddedEnd(begin,count,end);
    uint64_t raw=uint64_t(begin)+count;
    assert(ok == (begin%4 == 0 && raw<=nano::maxSlots));
    if (ok) {
        assert(end%4==0 && end<=nano::maxSlots);
        assert(raw<=end && end-raw<=3);
        assert(end*sizeof(nano::Slot)<=192512);
    }
}

static void checkSlot(uint32_t base, uint32_t tail, uint32_t count, uint32_t rank) {
    uint32_t slot=UINT32_MAX;
    bool ok=nano::routeSlot(base,tail,count,rank,slot);
    uint64_t n=uint64_t(count/16+(count%16>8))*16;
    uint64_t tailCount=count%16<9 ? count%16 : 0;
    bool valid=count<=nano::maxRoutes && rank<count && base<=nano::maxSlots &&
               base%16==0 && tail%4==0 && uint64_t(base)+n<=tail &&
               uint64_t(tail)+tailCount<=nano::maxSlots;
    assert(ok==valid);
    if (!ok) {
        assert(slot==UINT32_MAX);
        return;
    }
    assert(slot<nano::maxSlots);
    if (rank<n) {
        assert(slot==uint64_t(base)+rank && slot<tail);
    } else {
        assert(slot==uint64_t(tail)+rank%16 && slot>=tail);
    }
}

#ifdef NANO_CBMC
extern unsigned nondet_uint();
int main() {
    checkEnd(nondet_uint(),nondet_uint());
    checkSlot(nondet_uint(),nondet_uint(),nondet_uint(),nondet_uint());
}
#else
#include <array>
#include <vector>

static void checkOrder(uint32_t n, uint32_t pool) {
    std::array<std::vector<uint32_t>,512> expected;
    std::vector<uint32_t> ids(n*10);
    uint32_t seed=20261218;
    for (uint32_t i=0; i<n*10; ++i) {
        seed=1664525u*seed+1013904223u;
        uint32_t id=pool ? 511-(seed>>8)%pool
                         : i<480*41 ? i/41 : 480+(i-480*41)/25;
        expected[id].push_back(i);
        ids[i]=id;
    }
    std::vector<nano::Slot> actual(nano::maxSlots);
    uint32_t full=UINT32_MAX;
    uint32_t slots=nano::orderRoutes(ids.data(),n,actual.data(),full);
    assert(slots>=n*10 && slots%4==0 && slots<=actual.size());
    assert(full%16==0 && full<=slots);
    if (!pool) assert(full==slots && slots==nano::maxSlots);
    uint32_t seen=0;
    for (uint32_t pass=0; pass<2; ++pass) {
        for (uint32_t e=0; e<512; ++e) {
            uint32_t size=uint32_t(expected[e].size());
            uint32_t end=size%16>=9 ? size : size/16*16;
            for (uint32_t i=pass ? end : 0; i<(pass ? size : end); ++i) {
                assert(seen<slots && actual[seen].expert==e && actual[seen].route==expected[e][i]);
                ++seen;
            }
            while (seen%(pass ? 4 : 16)!=0) {
                assert(seen<slots && actual[seen].expert==e && actual[seen].route==UINT32_MAX);
                ++seen;
            }
        }
        assert(seen==(pass ? slots : full));
    }
    ids.back()=512;
    assert(!nano::orderRoutes(ids.data(),n,actual.data(),full));
    assert(!nano::orderRoutes(ids.data(),0,actual.data(),full));
    assert(!nano::orderRoutes(ids.data(),2049,actual.data(),full));
    assert(!nano::orderRoutes(ids.data(),n,nullptr,full));
    assert(!nano::orderRoutes(nullptr,n,actual.data(),full));
}

int main() {
    for (uint32_t i=0; i<=nano::maxSlots+1; ++i) {
        for (uint32_t j=0; j<16; ++j) checkEnd(i,j);
        checkEnd(i,UINT32_MAX);
    }
    checkEnd(UINT32_MAX,UINT32_MAX);
    for (uint32_t count=0; count<=65; ++count) {
        for (uint32_t rank=0; rank<=count; ++rank) {
            checkSlot(16,80,count,rank);
            checkSlot(16,79,count,rank);
            checkSlot(16,16,count,rank);
            checkSlot(16,nano::maxSlots,count,rank);
        }
    }
    checkSlot(0,0,UINT32_MAX,1);
    checkSlot(0,UINT32_MAX,1,1);
    checkSlot(UINT32_MAX,0,2,1);
    checkOrder(2048,0);
    for (uint32_t n:{1,2,3,4,5,15,16,17,63,64,102,103,127,128,129,1916,1924,2047,2048})
        for (uint32_t pool:{1,2,10,32,128,511,512}) checkOrder(n,pool);
}
#endif
