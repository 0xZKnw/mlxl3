struct Q4FitqPanelIndex {
    uint row, column;
};

inline Q4FitqPanelIndex q4_fitq_panel_index(uint index) {
    const uint tile = index / 64;
    const uint step = index % 64;
    Q4FitqPanelIndex pos;
    pos.row = (tile / 4) * 16 + step / 4;
    pos.column = (tile % 4) * 16 + (step % 4) * 4;
    return pos;
}

inline int q4_fitq_unsigned_dot(int signed_dot, int sum) {
    return signed_dot + 128 * sum;
}

#ifndef Q4_FITQ_MPP_INDEX_ONLY
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// One contiguous 16x16 FITQ tile contains 64 successive four-weight words.
// Adjacent lanes decode successive steps of a tile. The matrix engine consumes
// a signed, row-major [output=64, input=64] panel from threadgroup memory.
template <uint Code>
inline void q4_fitq_panel(device const uint* stream, threadgroup uint* panel,
                          uint out0, uint k0, uint thread_id) {
    for (uint index = thread_id; index < 64 * 64 / 4; index += 128) {
        const auto pos = q4_fitq_panel_index(index);
        const uint step = index % 64;
        const uint offset = q4_fitq_tile_start(IN, q4_words[Code], out0 + pos.row, k0 + pos.column);
        panel[pos.row * 16 + pos.column / 4] = fitq_decode4<Code>(stream + offset, step, 256)
                                      ^ 0x80808080u;
    }
}
#endif
