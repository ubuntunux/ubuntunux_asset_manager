// Native 1.0x Display-Resolution 3D DebugWire & Selection Outline Shader (`Phase 7-F`).
struct DebugWirePushConstants {
    float4x4 view_proj_cam_rel; // 64 bytes <= 128B
};

[[vk::push_constant]]
DebugWirePushConstants g_dw_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position   : POSITION;
    [[vk::location(1)]] float4 color_rgba : COLOR0;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float4 color    : COLOR0;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput o;
    o.clip_pos = mul(g_dw_pc.view_proj_cam_rel, float4(input.position, 1.0));
    o.color = input.color_rgba;
    return o;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    return input.color;
}
