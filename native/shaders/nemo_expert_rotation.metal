// The Rust preamble binds `scales` to this expert's own vector.
short i = short(thread_position_in_threadgroup.x);
uint row = threadgroup_position_in_grid.y;
uint base = threadgroup_position_in_grid.x * 128u;
#if defined(NEMO_TWO_LATENTS)
uint src = (row / NEMO_TWO_LATENTS) * WIDTH + base;
#else
uint src = (x_shape[0] == 1 ? 0u : row * WIDTH) + base;
#endif
uint dst = row * WIDTH + base;
threadgroup half narrow[128];
#if ACTIVATE
threadgroup float wide[128];
#endif
for (short r = 0; r < 16; ++r) {
    uint j = uint(i * 16 + r);
    float value = x[src + j];
#if INPUT_ROTATION
    narrow[j] = half(value) * scales[base + j];
#else
    narrow[j] = half(value);
#endif
#if ACTIVATE
    wide[j] = value;
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);
mlxl3_hadamard128_mlx(narrow, i);
#if ACTIVATE
mlxl3_hadamard128_mlx(wide, i);
#endif
float norm = as_type<float>(uint(SCALE_BITS));
for (short r = 0; r < 16; ++r) {
    uint j = uint(i * 16 + r);
#if INPUT_ROTATION
    uint lane = (j & ~15u) | ((j & 12u) >> 1u) | (j & 1u) | ((j & 2u) << 2u);
    y[dst + j] = half(float(narrow[lane]) * norm);
#else
    half value = half(float(narrow[j]) * norm) * scales[base + j];
#if ACTIVATE
    if ((as_type<ushort>(value) & 0x7c00u) == 0x7c00u)
        value = half((wide[j] * norm) * float(scales[base + j]));
    float clamped = metal::precise::tanh(float(value) * 0.0625f) * 16.0f;
    float positive = clamped < 0.0f ? 0.0f : clamped;
    y[dst + j] = positive * positive;
#else
    y[dst + j] = float(value);
#endif
#endif
}
