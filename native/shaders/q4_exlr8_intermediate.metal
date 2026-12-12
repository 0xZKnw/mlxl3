uint i = thread_position_in_grid.x, route = thread_position_in_grid.y;
uint e = uint(ids[route]);
size_t at = size_t(route) * IN + i;
if (e < EXPERTS) {
    size_t scale = size_t(e) * IN + i;
    float g = gate[at] * float(gs[scale]);
    float u = up[at] * float(us[scale]);
    out[at] = (g / (1.0f + exp(-g))) * u * float(ds[scale]);
} else {
    out[at] = 0.0f;
}
