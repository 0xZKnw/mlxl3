// Four little-endian E4M3FN codes produced by nemochonk_fp8_write.
inline float4 nemo_unpack(uint word) {
    uint4 bytes = (uint4(word) >> uint4(0, 8, 16, 24)) & 255u;
    uint4 mag = bytes & 127u;
    float4 value = select(as_type<float4>((mag + 960u) << 20u),
                          float4(mag) * (1.0f / 512.0f), mag < 8u);
    return as_type<float4>(as_type<uint4>(value) | ((bytes & 128u) << 24u));
}
