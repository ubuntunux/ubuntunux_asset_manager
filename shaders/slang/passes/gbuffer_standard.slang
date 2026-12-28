#include "../common/bindless.slang"

// Standard PBR + Unlit Emissive G-Buffer pass (`Phase 7-B`, `ADR-002` / `ADR-008`).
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
    nointerpolation float dither_alpha : TEXCOORD5;
};

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, input.position);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, input.position);

    float4 cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    float4 prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));

    VertexOutput o;
    o.clip_pos = cur_clip;
    o.cur_clip = cur_clip;
    o.prev_clip = prev_clip;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    float packed_dither = asfloat(inst.mesh_material_skin.w);
    o.dither_alpha = (g_gb_pc.dither_override > 0.001) ? g_gb_pc.dither_override
                   : ((packed_dither > 0.001) ? packed_dither : 1.0);
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    stbn_dither_discard(input.clip_pos.xy, input.dither_alpha, g_gb_pc.frame_index);

    MaterialDataGpu mat = g_materials[input.mat_idx];
    float4 tex_albedo = sample_bindless(mat.textures_0.x, input.uv);
    float3 albedo = mat.base_color_factor.rgb * tex_albedo.rgb;
    float em_strength = mat.emissive_factor_intensity.w * max(max(mat.emissive_factor_intensity.r, mat.emissive_factor_intensity.g), mat.emissive_factor_intensity.b);

    uint shading_id = uint(round(clamp(mat.pbr_shading.w, 0.0, 4.0)));
    if (shading_id == SHADING_UNLIT) {
        albedo = max(albedo, mat.emissive_factor_intensity.rgb * max(mat.emissive_factor_intensity.w, 1.0));
    }

    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(
        albedo,
        em_strength,
        mat.pbr_shading.x,
        mat.pbr_shading.y,
        input.world_normal,
        input.world_normal,
        shading_id,
        vel
    );
}
