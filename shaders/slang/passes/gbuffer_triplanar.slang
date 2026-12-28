#include "../common/bindless.slang"

// UV-less Triplanar cliff/cave G-Buffer pass (`Phase 7-B`).
struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float4 cur_clip      : TEXCOORD0;
    float4 prev_clip     : TEXCOORD1;
    float3 world_pos     : TEXCOORD2;
    float3 world_normal  : TEXCOORD3;
    nointerpolation uint mat_idx : TEXCOORD4;
};

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    InstanceDataGpu inst = g_instances[base_instance + instance_id];
    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, input.position);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, input.position);

    VertexOutput o;
    o.cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    o.prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));
    o.clip_pos = o.cur_clip;
    o.world_pos = cur_pos + g_frame.camera_world_pos_time.xyz;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.mat_idx = inst.mesh_material_skin.x;
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float scale = max(mat.surface_params_0.x, 0.05);
    float3 n = normalize(input.world_normal);
    float3 w = pow(abs(n), float3(4.0, 4.0, 4.0));
    w /= max(w.x + w.y + w.z, 1e-5);

    float3 cx = sample_bindless(mat.textures_0.x, input.world_pos.yz * scale).rgb;
    float3 cy = sample_bindless(mat.textures_1.x, input.world_pos.xz * scale).rgb;
    float3 cz = sample_bindless(mat.textures_0.x, input.world_pos.xy * scale).rgb;
    float3 albedo = (cx * w.x + cy * w.y + cz * w.z) * mat.base_color_factor.rgb;

    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, mat.emissive_factor_intensity.w, mat.pbr_shading.x, mat.pbr_shading.y, n, n, SHADING_DEFAULT_LIT, vel);
}
