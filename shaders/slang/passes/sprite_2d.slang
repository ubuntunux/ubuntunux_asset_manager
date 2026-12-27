// First-class 2D / HD-2D orthographic SpriteBatch & TileChunk shader (`Phase 3`, ADR-008).
struct Sprite2dPushConstants {
    float4x4 ortho_view_proj; // 64 bytes
    float4 tint_rgba;         // 16 bytes
    float4 snap_params;       // 16 bytes: x=pixel_snap, y=alpha_cutoff, z=inv_res_x, w=inv_res_y
};

[[vk::push_constant]]
Sprite2dPushConstants g_sprite;

[[vk::binding(0, 0)]]
Sampler2D g_atlas_tex;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float2 uv       : TEXCOORD0;
    [[vk::location(2)]] float4 color    : COLOR0;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out_v;
    float3 pos = input.position;
    if (g_sprite.snap_params.x > 0.5) {
        pos.x = floor(pos.x + 0.5);
        pos.y = floor(pos.y + 0.5);
    }
    out_v.clip_pos = mul(g_sprite.ortho_view_proj, float4(pos, 1.0));
    out_v.uv = input.uv;
    out_v.color = input.color * g_sprite.tint_rgba;
    return out_v;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float4 texel = g_atlas_tex.Sample(input.uv);
    float4 col = texel * input.color;
    if (col.a < g_sprite.snap_params.y) {
        discard;
    }
    return col;
}
