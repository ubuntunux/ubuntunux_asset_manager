#include "../common/camera.slang"

struct DrawPushConstants {
    float4x4 camera_relative_model; // 64 bytes
    float4 base_color_factor;       // 16 bytes
    float4 pbr_params;              // 16 bytes: x=roughness, y=metallic, z=ambient, w=has_albedo_tex
};

[[vk::push_constant]]
DrawPushConstants g_draw;

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(1, 0)]]
Sampler2D g_albedo_map;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float3 cam_rel_pos   : TEXCOORD0;
    float3 world_normal  : TEXCOORD1;
    float2 uv            : TEXCOORD2;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out_v;
    float3 cam_rel_pos = transform_camera_relative_position(
        g_draw.camera_relative_model,
        input.position
    );
    out_v.clip_pos = mul(g_camera.view_proj_cam_rel, float4(cam_rel_pos, 1.0));
    out_v.cam_rel_pos = cam_rel_pos;
    out_v.world_normal = transform_world_normal(g_draw.camera_relative_model, input.normal);
    out_v.uv = input.uv;
    return out_v;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    float3 albedo = g_draw.base_color_factor.rgb;
    if (g_draw.pbr_params.w > 0.5) {
        albedo *= g_albedo_map.Sample(input.uv).rgb;
    }

    float3 view_dir = normalize(-input.cam_rel_pos);
    float3 lit = eval_simple_pbr_lighting(
        albedo,
        input.world_normal,
        view_dir,
        g_camera.sun_dir_intensity.xyz,
        g_camera.sun_dir_intensity.w,
        g_draw.pbr_params.x,
        g_draw.pbr_params.y,
        g_draw.pbr_params.z
    );
    return float4(lit, g_draw.base_color_factor.a);
}
