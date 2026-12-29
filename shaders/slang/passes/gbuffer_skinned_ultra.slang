#include "../common/bindless.slang"

// Procedural 32B-Arena-Compatible Skinned G-Buffer Pass (`StoneAge Ultra`).
// Uses identical bone deformation weighting to `shadow_depth_ultra.slang` so skinned
// shadows, world normals, and dual-palette `RT3 SceneVelocity` stay perfectly synced.

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VertexOutput {
    float4 clip_pos     : SV_Position;
    float4 cur_clip     : TEXCOORD0;
    float4 prev_clip    : TEXCOORD1;
    float3 world_normal : TEXCOORD2;
    float2 uv           : TEXCOORD3;
    nointerpolation uint mat_idx : TEXCOORD4;
};

float4x4 eval_ultra_bone_mat(uint skin_offset, float3 pos, bool use_curr) {
    float h = saturate(pos.y * 0.45);
    float w_limb = saturate((abs(pos.x) - 0.12) * 3.0);
    float w_root = 1.0 - max(h * 0.7, w_limb * 0.6);
    float w_torso = h * (1.0 - w_limb);
    float w_arm = w_limb * (0.4 + 0.6 * h);
    float sum_w = max(w_root + w_torso + w_arm, 1e-4);
    uint b_arm = (pos.x < 0.0) ? 2u : 3u;
    if (use_curr) {
        return (g_curr_bones[skin_offset + 0u] * w_root
              + g_curr_bones[skin_offset + 1u] * w_torso
              + g_curr_bones[skin_offset + b_arm] * w_arm) / sum_w;
    }
    return (g_prev_bones[skin_offset + 0u] * w_root
          + g_prev_bones[skin_offset + 1u] * w_torso
          + g_prev_bones[skin_offset + b_arm] * w_arm) / sum_w;
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    uint skin_off = inst.mesh_material_skin.y;

    float3 local_cur = input.position;
    float3 local_prev = input.position;
    float3 local_n = input.normal;
    if (skin_off > 0u) {
        float4x4 mc = eval_ultra_bone_mat(skin_off, input.position, true);
        float4x4 mp = eval_ultra_bone_mat(skin_off, input.position, false);
        local_cur = mul(mc, float4(input.position, 1.0)).xyz;
        local_prev = mul(mp, float4(input.position, 1.0)).xyz;
        local_n = mul(float3x3(mc[0].xyz, mc[1].xyz, mc[2].xyz), input.normal);
    }

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, local_cur);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, local_prev);

    VertexOutput o;
    o.cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    o.prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));
    o.clip_pos = o.cur_clip;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, local_n);
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float3 albedo = mat.base_color_factor.rgb * sample_bindless(mat.textures_0.x, input.uv).rgb;
    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    uint shading_id = uint(round(clamp(mat.pbr_shading.w, 0.0, 4.0)));
    float em_str = mat.emissive_factor_intensity.w
        * max(max(mat.emissive_factor_intensity.r, mat.emissive_factor_intensity.g), mat.emissive_factor_intensity.b);
    return pack_gbuffer(albedo, em_str, mat.pbr_shading.x, mat.pbr_shading.y, input.world_normal, input.world_normal, shading_id, vel);
}
