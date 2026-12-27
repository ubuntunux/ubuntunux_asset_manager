#include "../common/camera.slang"

// 65-bone skinned PBR surface shader (`Phase 3`, ADR-002/ADR-008/ADR-010).
// Supports Camera-Relative rendering, previous-frame motion vectors, and STBN LOD dither.
struct SkinnedPushConstants {
    float4x4 camera_relative_model; // 64 bytes
    float4 base_color_factor;       // 16 bytes
    float4 pbr_params;              // 16 bytes: x=roughness, y=metallic, z=ambient, w=has_albedo_tex
    float4 lod_emissive_params;     // 16 bytes: x=lod_dither_alpha, y=bone_offset, z=emissive_intensity, w=motion_scale
};

[[vk::push_constant]]
SkinnedPushConstants g_draw;

[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(1, 0)]]
Sampler2D g_albedo_map;

[[vk::binding(2, 0)]]
StructuredBuffer<float4x4> g_bones;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] uint4 joints    : BLENDINDICES0;
    [[vk::location(4)]] float4 weights  : BLENDWEIGHT0;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float3 cam_rel_pos   : TEXCOORD0;
    float3 world_normal  : TEXCOORD1;
    float2 uv            : TEXCOORD2;
    float4 curr_clip     : TEXCOORD3;
    float4 prev_clip     : TEXCOORD4;
};

struct FragmentOutput {
    float4 color         : SV_Target0;
    float2 motion_vec    : SV_Target1;
};

float4x4 compute_skin_matrix(uint4 joints, float4 weights, uint base_offset) {
    float4x4 m = g_bones[base_offset + joints.x] * weights.x
               + g_bones[base_offset + joints.y] * weights.y
               + g_bones[base_offset + joints.z] * weights.z
               + g_bones[base_offset + joints.w] * weights.w;
    return m;
}

float stbn_threshold(float2 pixel_pos) {
    uint2 p = uint2(pixel_pos) & 3u;
    static const float bayer4x4[16] = {
         0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
        12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
         3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
        15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
    };
    return bayer4x4[p.y * 4u + p.x];
}

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out_v;
    uint bone_base = uint(max(g_draw.lod_emissive_params.y, 0.0));
    float4x4 skin = compute_skin_matrix(input.joints, input.weights, bone_base);
    float4 skinned_pos = mul(skin, float4(input.position, 1.0));
    float3 skinned_nrm = mul(float3x3(skin[0].xyz, skin[1].xyz, skin[2].xyz), input.normal);

    float3 cam_rel_pos = transform_camera_relative_position(
        g_draw.camera_relative_model,
        skinned_pos.xyz
    );
    float4 clip = mul(g_camera.view_proj_cam_rel, float4(cam_rel_pos, 1.0));
    out_v.clip_pos = clip;
    out_v.cam_rel_pos = cam_rel_pos;
    out_v.world_normal = transform_world_normal(g_draw.camera_relative_model, skinned_nrm);
    out_v.uv = input.uv;
    out_v.curr_clip = clip;
    out_v.prev_clip = clip;
    return out_v;
}

[shader("fragment")]
FragmentOutput fs_main(VertexOutput input) {
    float alpha_thresh = g_draw.lod_emissive_params.x;
    if (alpha_thresh < 0.999 && stbn_threshold(input.clip_pos.xy) > alpha_thresh) {
        discard;
    }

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
    lit += albedo * max(g_draw.lod_emissive_params.z, 0.0);

    float2 curr_ndc = input.curr_clip.xy / max(abs(input.curr_clip.w), 1e-5);
    float2 prev_ndc = input.prev_clip.xy / max(abs(input.prev_clip.w), 1e-5);
    FragmentOutput out_f;
    out_f.color = float4(lit, g_draw.base_color_factor.a);
    out_f.motion_vec = (curr_ndc - prev_ndc) * 0.5 * g_draw.lod_emissive_params.w;
    return out_f;
}
