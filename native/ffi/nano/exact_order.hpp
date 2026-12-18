// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>

namespace nano {
struct Slot {
    uint32_t expert;
    uint32_t route;
};
constexpr uint32_t maxRoutes = 2048 * 10;
// Only each expert's tail needs padding. UINT32_MAX marks a padded slot.
constexpr uint32_t maxSlots = maxRoutes + 7 * 512;

// The last nine to fifteen routes fill one extra 16-row matrix tile.
inline uint32_t matrixCount(uint32_t count) {
    return (count+7u)&~15u;  // Caller checks count <= maxRoutes.
}

inline bool paddedEnd(uint32_t begin, uint32_t count, uint32_t& end) {
    if (begin > maxSlots || (begin % 4) || count > maxSlots - begin) return false;
    end = begin + ((count + 3) & ~3u);
    return true;
}

// The expert's complete 16-row groups precede the common tail region.
// Reject malformed bounds before addition, even for arbitrary u32 input.
inline bool routeSlot(uint32_t full, uint32_t tail, uint32_t count, uint32_t rank, uint32_t& slot) {
    if (rank>=count || count>maxRoutes || full>maxSlots || tail>maxSlots ||
        full%16 || tail%4) return false;
    uint32_t main=matrixCount(count);
    uint32_t remaining=count>main ? count-main : 0;
    if (tail<full+main || tail+remaining>maxSlots) return false;
    slot=rank<main ? full+rank : tail+(rank-main);
    return true;
}

// The destination has maxSlots entries. Give the matrix kernels all
// complete and mostly full groups, then place each 0..8-row remainder in groups of four.
// Preserve input order for each expert, including duplicate expert IDs.
inline uint32_t orderRoutes(const uint32_t* ids, uint32_t rows, Slot* dest, uint32_t& fullSlots) {
    fullSlots=0;
    if (!rows || rows>2048 || !ids || !dest) return 0;
    uint32_t counts[512]={}, starts[512], tails[512], ranks[512]={};
    uint32_t routes=rows*10;
    for (uint32_t i=0; i<routes; ++i) {
        if (ids[i]>=512) return 0;
        ++counts[ids[i]];
    }
    uint32_t total=0;
    for (uint32_t e=0; e<512; ++e) {
        starts[e]=total;
        uint32_t main=matrixCount(counts[e]);
        if (main>maxSlots-total) return 0;
        for (uint32_t i=counts[e]; i<main; ++i) {
            dest[total+i].expert=e;
            dest[total+i].route=UINT32_MAX;
        }
        total+=main;
    }
    fullSlots=total;
    for (uint32_t e=0; e<512; ++e) {
        tails[e]=total;
        uint32_t count=counts[e]%16, end;
        if (count>=9) count=0;
        if (!paddedEnd(total,count,end)) return 0;
        for (uint32_t i=total+count; i<end; ++i) {
            dest[i].expert=e;
            dest[i].route=UINT32_MAX;
        }
        total=end;
    }
    for (uint32_t i=0; i<routes; ++i) {
        uint32_t e=ids[i], index;
        if (!routeSlot(starts[e],tails[e],counts[e],ranks[e]++,index)) return 0;
        dest[index].expert=e;
        dest[index].route=i;
    }
    return total;
}
}  // namespace nano
