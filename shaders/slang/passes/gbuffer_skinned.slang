#include "../common/bindless.slang"

// 65-bone Skinned G-Buffer pass with dual-palette skeletal SceneVelocity (`Phase 7-B`).
struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
    [[vk::location(4)]] uint4  joints   : BLENDINDICES;
    [[vk::location(5)]] float4 weights  : BLENDWEIGHT;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float4 cur_clip      : TEXCOORD0;
    float4 prev_clip     : TEXCOORD1;
    float3 world_normal  : TEXCOORD2;
    float2 uv            : TEXCOORD3;
    nointerpolation uint mat_idx : TEXCOORD4;
};

float4x4 eval_skin_curr(uint base_offset, uint4 j, float4 w) {
    return g_curr_bones[base_offset + j.x] * w.x
         + g_curr_bones[base_offset + j.y] * w.y
         + g_curr_bones[base_offset + j.z] * w.z
         + g_curr_bones[base_offset + j.w] * w.w;
}

float4x4 eval_skin_prev(uint base_offset, uint4 j, float4 w) {
    return g_prev_bones[base_offset + j.x] * w.x
         + g_prev_bones[base_offset + j.y] * w.y
         + g_prev_bones[base_offset + j.z] * w.z
         + g_prev_bones[base_offset + j.w] * w.w;
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    uint bone_offset = inst.mesh_material_skin.y;

    float4x4 sc = eval_skin_curr(bone_offset, input.joints, input.weights);
    float4x4 sp = eval_skin_prev(bone_offset, input.joints, input.weights);

    float3 local_cur = mul(sc, float4(input.position, 1.0)).xyz;
    float3 local_prev = mul(sp, float4(input.position, 1.0)).xyz;
    float3 skinned_n = mul(float3x3(sc[0].xyz, sc[1].xyz, sc[2].xyz), input.normal);

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, local_cur);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, local_prev);

    VertexOutput o;
    o.cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    o.prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));
    o.clip_pos = o.cur_clip;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, skinned_n);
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
    return pack_gbuffer(albedo, mat.emissive_factor_intensity.w, mat.pbr_shading.x, mat.pbr_shading.y, input.world_normal, input.world_normal, shading_id, vel);
}
