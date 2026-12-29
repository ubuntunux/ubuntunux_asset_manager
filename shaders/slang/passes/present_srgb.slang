// Zero-Double-Gamma Fullscreen Triangle Swapchain Presenter.
// If swapchain format is `*_SRGB`, applies exact sRGB->Linear EOTF so hardware
// sRGB encoding reproduces the tonemapped LDR frame 1:1.

struct PresentPc {
    uint swapchain_is_srgb;
    uint flip_y;
    uint pad0;
    uint pad1;
}; // 16B <= 128B

[[vk::push_constant]]
PresentPc g_pc;

[[vk::binding(0, 0)]]
Sampler2D g_final_ldr;

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float2 uv       : TEXCOORD0;
};

[shader("vertex")]
VertexOutput vs_main(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    float2 uv = float2((vid == 1u) ? 2.0 : 0.0, (vid == 2u) ? 2.0 : 0.0);
    if (g_pc.flip_y != 0u) {
        uv.y = 1.0 - uv.y;
    }
    VertexOutput o;
    o.clip_pos = float4(pos, 0.0, 1.0);
    o.uv = uv;
    return o;
}

float3 srgb_to_linear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow((max(c, float3(0.0)) + 0.055) / 1.055, float3(2.4));
    return select(c <= float3(0.04045), lo, hi);
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 tex = g_final_ldr.Sample(input.uv);
    float3 rgb = (g_pc.swapchain_is_srgb != 0u) ? srgb_to_linear(tex.rgb) : tex.rgb;
    return float4(rgb, 1.0);
}
