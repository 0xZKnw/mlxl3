inline half4 exact_hadamard(half4 v, uint lane) {
    float4 x = float4(v);
    float4 a = float4(x.x+x.y, x.x-x.y, x.z+x.w, x.z-x.w);
    x = float4(a.xy+a.zw, a.xy-a.zw);
    #pragma unroll
    for (ushort mask=1; mask<32; mask*=2) {
        float4 other = simd_shuffle_xor(x, mask);
        x = (lane & mask) ? other-x : x+other;
        if (mask==2) x = float4(half4(x));
    }
    return half4(float4(half4(x))*0.0883883461356163f);
}
