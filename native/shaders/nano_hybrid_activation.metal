// Pack a pair of residues as four half values for the sparse MPP input
// followed by two half2 values for the two 8x8 SIMD row tiles.
uint i = thread_position_in_grid.x;
uint lane = (i >> 3) & 31;
uint lr = ((lane & 16) >> 2) | ((lane & 6) >> 1);
uint lc = ((lane & 8) >> 1) | ((lane & 1) << 1) | (i & 1);
uint halfblock = (i & 2) << 2;
uint tbase = ((i / 256) % (TK / 8)) * 8;
uint r = i / (TK * 32) * 2 + ((i >> 2) & 1);
uint m = halfblock + lr;
uint t = tbase + lc;
if ((i & 4) == 0) {
    m = lr + (i & 1) * 8;
    t = tbase + ((lane & 1) << 1) + ((lane & 8) >> 3) + ((i & 2) << 1);
}
uint z = (r % 128) + 128 * (t + DEPTH * ((r / 128) % NS));
uint row = (r / (128 * NS)) * 16 + m;
u[i] = t < DEPTH ? xhat[row * D + z] : half(0);
