uint o = thread_position_in_grid.x, row = thread_position_in_grid.y;
float total = 0.0f;
for (uint p = 0; p < PICKS; ++p) {
    size_t route = size_t(row) * PICKS + p;
    uint e = uint(ids[route]);
    if (e < EXPERTS) {
        float y = x[route * OUT + o] * float(sv[size_t(e) * (OUT / 128u) + o / 128u]);
        total = fma(y, float(scores[route]), total);
    }
}
out[size_t(row) * OUT + o] = total * signs[o];
