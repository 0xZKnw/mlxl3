// Each row's argsort is a permutation: every thread owns a distinct destination
// block. The extra rank, when present, owns the uncompressed tail.
uint rank = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint rows = uint(params[0]), blocks = uint(params[1]);
uint start = uint(params[2]), length = uint(params[3]);
if (row >= rows || rank > blocks || (rank == blocks && length % RATIO == 0)) return;

uint block = rank == blocks ? blocks : order[ulong(row) * blocks + rank];
uint first = block * RATIO;
uint position = start + row;
uint visible = (position + 1u) / RATIO;
bool keep = visible <= KEEP || block >= visible || rank + uint(KEEP) >= blocks;
half value = keep ? half(0.0h) : half(-INFINITY);
ulong base = ulong(row) * length + first;
#if RATIO == 4
if (length % 4u == 0u) {
    // All blocks and row strides are half4-aligned.
    uint4 keys = uint4(first) + uint4(0u, 1u, 2u, 3u);
    reinterpret_cast<device half4*>(out)[base / 4u] =
        select(half4(-INFINITY), half4(value), keys <= uint4(position));
    return;
}
#endif
uint width = min(uint(RATIO), length - first);
for (uint lane = 0u; lane < width; ++lane) {
    out[base + lane] = first + lane <= position ? value : half(-INFINITY);
}
