#include "../common/camera.slang"

// CDLOD terrain + Hole Mask + Triplanar cliff blend + wind-sway foliage (`Phase 3`, ADR-010).
struct LandscapePushConstants {
    float4x4 camera_relative_model; // 64 bytes
    float4 terrain_params;          // 16 bytes: x=morph_k, y=wind_time, z=triplanar_scale, w=hole_cutoff
    float4 ground_color;            // 16 bytes
    float4 rock_color;              // 16 bytes
};

[[vk::push_constant]]
LandscapePushConstants g_land;

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(1, 0)]]
Sampler2D g_hole_mask_tex;

struct VertexInput {
    [[vk::location(0)]] float3 position    : POSITION;
    [[vk::location(1)]] float3 normal      : NORMAL;
    [[vk::location(2)]] float2 uv          : TEXCOORD0;
    [[vk::location(3)]] float morph_delta  : TEXCOORD1;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float3 cam_rel_pos   : TEXCOORD0;
    float3 world_normal  : TEXCOORD1;
    float2 uv            : TEXCOORD2;
    float3 local_pos     : TEXCOORD3;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out_v;
    float3 pos = input.position;
    pos.y += input.morph_delta * clamp(g_land.terrain_params.x, 0.0, 1.0);
    float sway = sin(g_land.terrain_params.y * 2.1 + pos.x * 0.7 + pos.z * 0.5) * 0.03;
    pos.x += sway * saturate(input.normal.y - 0.85);

    float3 cam_rel_pos = transform_camera_relative_position(g_land.camera_relative_model, pos);
    out_v.clip_pos = mul(g_camera.view_proj_cam_rel, float4(cam_rel_pos, 1.0));
    out_v.cam_rel_pos = cam_rel_pos;
    out_v.world_normal = transform_world_normal(g_land.camera_relative_model, input.normal);
    out_v.uv = input.uv;
    out_v.local_pos = pos;
    return out_v;
}

float3 triplanar_blend_weights(float3 n) {
    float3 w = abs(normalize(n));
    w = pow(w, float3(4.0, 4.0, 4.0));
    return w / max(w.x + w.y + w.z, 1e-5);
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float hole = g_hole_mask_tex.Sample(input.uv).r;
    if (hole > g_land.terrain_params.w) {
        discard;
    }

    float3 n = normalize(input.world_normal);
    float3 w = triplanar_blend_weights(n);
    float slope_rock = saturate(1.0 - w.y * 1.15);
    float grain = 0.92 + 0.08 * sin(input.local_pos.x * g_land.terrain_params.z)
                              * cos(input.local_pos.z * g_land.terrain_params.z);
    float3 albedo = lerp(g_land.ground_color.rgb, g_land.rock_color.rgb, slope_rock) * grain;

    float3 view_dir = normalize(-input.cam_rel_pos);
    float3 lit = eval_simple_pbr_lighting(
        albedo,
        n,
        view_dir,
        g_camera.sun_dir_intensity.xyz,
        g_camera.sun_dir_intensity.w,
        lerp(0.85, 0.72, slope_rock),
        0.02,
        0.9
    );
    return float4(lit, 1.0);
}
