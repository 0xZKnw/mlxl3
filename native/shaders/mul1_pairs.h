// Sum adjacent bytes in two 16-bit lanes. bits = low_bytes + 256 * high_bytes.
static inline unsigned int mlxl3_mul1_pairs(unsigned int bits) {
    return bits - 255u * ((bits >> 8) & 0x00ff00ffu);
}
