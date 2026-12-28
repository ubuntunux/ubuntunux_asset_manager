#include "../common/bindless.slang"

// GPU-instanced Foliage / Grass cantilever wind G-Buffer pass with exact wind SceneVelocity (`Phase 7-B`).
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

float3 eval_wind_offset(float3 local_pos, float t, float phase_seed) {
    float2 wind_dir = normalize(g_frame.wind_dir_strength.xz + float2(1e-4, 0.0));
    float freq = max(g_frame.wind_dir_strength.y, 0.25);
    float strength = max(g_frame.wind_dir_strength.w, 0.02);
    float height_weight = saturate(local_pos.y * 0.85);
    float flex = height_weight * height_weight;
    float gust = sin(t * freq * 2.4 + phase_seed) + 0.45 * cos(t * freq * 4.3 + phase_seed * 1.7);
    float disp = gust * strength * flex;
    return float3(wind_dir.x * disp, -abs(disp) * 0.12 * flex, wind_dir.y * disp);
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    float t_cur = g_frame.camera_world_pos_time.w;
    float t_prev = t_cur - (1.0 / 60.0);
    float phase = float(inst.draw_cmd_template.w & 1023u) * 0.37;

    float3 local_cur = input.position + eval_wind_offset(input.position, t_cur, phase);
    float3 local_prev = input.position + eval_wind_offset(input.position, t_prev, phase);

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, local_cur);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, local_prev);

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
    float4 tex = sample_bindless(mat.textures_0.x, input.uv);
    float cutoff = (mat.surface_params_0.x > 0.01) ? mat.surface_params_0.x : 0.4;
    if (tex.a < cutoff) {
        discard;
    }

    float3 albedo = mat.base_color_factor.rgb * tex.rgb;
    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, 0.0, mat.pbr_shading.x, 0.0, input.world_normal, input.world_normal, SHADING_FOLIAGE, vel);
}
