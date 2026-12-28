#include "../common/bindless.slang"

// Character Face split expression UV atlas compositing + Subsurface shading ID (`Phase 7-B`).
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
    float3 world_normal  : TEXCOORD2;
    float2 uv            : TEXCOORD3;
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
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float3 skin_base = mat.base_color_factor.rgb * sample_bindless(mat.textures_0.x, input.uv).rgb;

    // Split eye/mouth expression UV rect remap:
    // surface_params_0 = (eye_u0, eye_v0, eye_u_scale, eye_v_scale)
    // surface_params_1 = (mouth_u0, mouth_v0, mouth_u_scale, mouth_v_scale)
    float2 eye_uv = mat.surface_params_0.xy + input.uv * max(mat.surface_params_0.zw, float2(0.01));
    float2 mouth_uv = mat.surface_params_1.xy + input.uv * max(mat.surface_params_1.zw, float2(0.01));

    float4 eye_sample = sample_bindless(mat.textures_0.w, eye_uv);
    float4 mouth_sample = sample_bindless(mat.textures_1.x, mouth_uv);
    float3 albedo = lerp(skin_base, eye_sample.rgb, eye_sample.a * step(0.45, input.uv.y));
    albedo = lerp(albedo, mouth_sample.rgb, mouth_sample.a * step(input.uv.y, 0.45));

    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, mat.emissive_factor_intensity.w, mat.pbr_shading.x, 0.0, input.world_normal, input.world_normal, SHADING_SUBSURFACE_FACE, vel);
}
