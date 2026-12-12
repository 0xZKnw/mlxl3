// Four consecutive FP16 bit patterns from a known complete, aligned block.
inline half4 hc12_quad(const device ushort* payload, const device uint* meta, uint elem) {
    uint d = meta[elem / 128u];
    uint addr = d & 0xffffffu;
    uint lane = (elem % 128u) / 4u;
    if ((d >> 31u) != 0u)
        return as_type<half4>(reinterpret_cast<const device ushort4*>(payload + addr)[lane]);
    uint a = payload[addr + lane];
    uint b = payload[addr + lane + 32u];
    uint c = payload[addr + lane + 64u];
    uint4 v(a & 4095u, (a >> 12u) | ((b & 255u) << 4u),
            (b >> 8u) | ((c & 15u) << 8u), c >> 4u);
    uint4 exp_bits = ((v >> 7u) & 15u) + ((d >> 24u) & 31u);
    return as_type<half4>(ushort4(((v & 2048u) << 4u) | (exp_bits << 10u) | ((v & 127u) << 3u)));
}
