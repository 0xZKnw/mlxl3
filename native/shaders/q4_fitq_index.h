// FITQ §5.1: tiles in [output / 16, input / 16] order; each step is four adjacent columns.
inline uint q4_fitq_tile_start(uint input, uint words, uint o, uint k) {
    return ((o / 16) * (input / 16) + k / 16) * words;
}
inline uint q4_fitq_step(uint o, uint k) {
    return ((o % 16) * 16 + k % 16) / 4;
}
// Subtract the integral part of the centre before converting the sum to float.
inline int q4_fitq_integer_part(int dot, int sum_a, uint centre256) {
    return dot - int(centre256 >> 8) * sum_a;
}
