// Forward Translucent GPU Particle Billboard, Weapon Ribbon Trail & 3D Rain Streak Shader.
struct FxTranslucentPushConstants {
    float4x4 view_proj_cam_rel; // 64 bytes <= 128B
};

[[vk::push_constant]]
FxTranslucentPushConstants g_fx_pc;

struct VertexInput {
    [[vk::location(0)]] float4 pos_pad : POSITION;
    [[vk::location(1)]] float4 uv_mode : TEXCOORD0; // xy = uv, z = 0 particle / 1 ribbon / 2 rain streak, w = life_t
    [[vk::location(2)]] float4 color   : COLOR0;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float4 uv_mode  : TEXCOORD0;
    float4 color    : COLOR0;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput o;
    o.clip_pos = mul(g_fx_pc.view_proj_cam_rel, float4(input.pos_pad.xyz, 1.0));
    o.uv_mode = input.uv_mode;
    o.color = input.color;
    return o;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float2 uv = input.uv_mode.xy;
    float mode = input.uv_mode.z;
    if (mode > 1.5) {
        // Crisp narrow motion-blurred rain streak (StoneAge rainy weather parity).
        float core = smoothstep(0.50, 0.08, abs(uv.x - 0.5));
        float v_fade = smoothstep(0.0, 0.22, uv.y) * smoothstep(1.0, 0.30, uv.y);
        float alpha = saturate(input.color.a * core * core * v_fade);
        float3 rgb = input.color.rgb * (0.95 + 0.45 * core);
        return float4(rgb, alpha);
    }
    if (mode < 0.5) {
        // Soft radial particle with glowing emissive core.
        float d = length(uv * 2.0 - 1.0);
        float mask = smoothstep(1.0, 0.08, d);
        float core = exp(-d * d * 4.5);
        float3 rgb = input.color.rgb * (1.0 + 0.85 * core);
        return float4(rgb, saturate(input.color.a * mask));
    }
    // Weapon ribbon trail: soft cross-ribbon edge + longitudinal energy taper.
    float edge = smoothstep(0.0, 0.25, uv.y) * smoothstep(1.0, 0.75, uv.y);
    float tail = smoothstep(0.0, 0.15, uv.x);
    float3 rgb = input.color.rgb * (1.15 + 0.65 * edge);
    return float4(rgb, saturate(input.color.a * edge * tail));
}
