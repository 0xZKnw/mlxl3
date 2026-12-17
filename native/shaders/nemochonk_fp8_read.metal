// Return FP32 so even the largest finite half rounded up to 65536 is safe.
uint t = thread_position_in_grid.x;
uint row = t / 160u;
uint group = (t / 32u) % 5u;
uint lane = t % 32u;
uint word;
float scale;
if (group < 4) {
    word = kv[row*132 + group*32 + lane];
    scale = as_type<float>(kv[row*132 + 128 + group]);
} else {
    word = keys[row*32 + lane];
    scale = scales[row];
}
for (uint i = 0; i < 4; ++i) {
    uint code = (word >> (8*i)) & 255u;
    uint mag = code & 127u;
    float value = mag < 8u ? float(mag) * (1.0f/512.0f)
        : as_type<float>((mag + 960u) << 20);
    result[4*t+i] = as_type<float>(as_type<uint>(value * scale) | ((code & 128u) << 24));
}
