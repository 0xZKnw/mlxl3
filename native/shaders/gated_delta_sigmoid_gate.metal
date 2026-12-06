// SPEED-2026-12-06-QWEN4-MIA-GDN-PREFILL-GLUE: Qwen4 Gated DeltaNet output gate in one dispatch,
// the arithmetic of the MLX chain `normalized.astype(F32) * z.astype(F32).sigmoid()` cast to F16.
uint index = thread_position_in_grid.x;
float x = float(z[index]);
float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
float gate = (x < 0) ? y : 1 - y;
out[index] = half(float(normalized[index]) * gate);
