#include "../common/bindless.slang"

// Unified Ocean / Lake / River / Waterfall Forward Translucent Shader (`Phase 7-D`).
// Consumes Global Set 0 bindless tables + Set 1 ocean displacement, opaque scene color & depth.
// `MaterialDataGpu.surface_params_0`: x=flow_speed, y=waterfall_flag(0/1), z=absorption, w=foam_boost

[[vk::binding(0, 1)]] Sampler2D g_ocean_disp_foam;
[[vk::binding(1, 1)]] Sampler2D g_scene_color_opaque;
[[vk::binding(2, 1)]] Sampler2D g_scene_depth_rev_z;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
};

struct VertexOutput {
    float4 clip_pos    : SV_Position;
    float3 world_cr    : TEXCOORD0;
    float3 world_n     : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    nointerpolation uint mat_idx : TEXCOORD3;
    float wave_foam    : TEXCOORD4;
};

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    MaterialDataGpu mat = g_materials[inst.mesh_material_skin.x];

    float time_s = g_frame.camera_world_pos_time.w;
    float flow_spd = mat.surface_params_0.x;
    float is_waterfall = mat.surface_params_0.y;

    float2 flow_uv = input.uv + float2(0.0, time_s * flow_spd * (is_waterfall > 0.5 ? 1.6 : 0.08));
    float4 disp = g_ocean_disp_foam.SampleLevel(flow_uv, 0.0);

    float3 local_pos = input.position;
    if (is_waterfall > 0.5) {
        local_pos.z += sin(input.uv.y * 12.0 - time_s * 5.0) * 0.08;
    } else {
        local_pos += float3(disp.x * 0.35, disp.y * 0.85, disp.z * 0.35);
    }

    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, local_pos);
    float3 n_cr = transform_cam_rel_dir(inst.camera_relative_model, input.normal);

    VertexOutput o;
    o.clip_pos = mul(g_frame.view_proj_cam_rel, float4(pos_cr, 1.0));
    o.world_cr = pos_cr;
    o.world_n = n_cr;
    o.uv = flow_uv;
    o.mat_idx = inst.mesh_material_skin.x;
    o.wave_foam = disp.w;
    return o;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float is_waterfall = mat.surface_params_0.y;
    float absorption = max(mat.surface_params_0.z, 0.25);
    float foam_boost = max(mat.surface_params_0.w, 0.5);
    float time_s = g_frame.camera_world_pos_time.w;

    // Sample local wave normal from displacement map finite differences.
    float2 eps = float2(1.0 / 128.0, 0.0);
    float h0 = g_ocean_disp_foam.Sample(input.uv).y;
    float hx = g_ocean_disp_foam.Sample(input.uv + eps.xy).y;
    float hz = g_ocean_disp_foam.Sample(input.uv + eps.yx).y;
    float3 n_ripple = normalize(float3((h0 - hx) * 6.5, 1.0, (h0 - hz) * 6.5));
    float3 N = normalize(input.world_n + (is_waterfall > 0.5 ? float3(0.0, 0.0, 0.0) : (n_ripple - float3(0.0, 1.0, 0.0)) * 0.65));

    float3 V = normalize(-input.world_cr);
    float3 L = normalize(g_frame.sun_dir_intensity.xyz);
    float ndv = max(dot(N, V), 0.001);
    float fresnel = 0.04 + 0.96 * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.0);

    // Screen UV for opaque scene refraction & shoreline depth foam.
    float2 suv = clamp(input.clip_pos.xy * g_frame.screen_size_inv.zw, 0.002, 0.998);
    float2 refr_uv = clamp(suv + N.xz * 0.018 * (is_waterfall > 0.5 ? 0.4 : 1.0), 0.002, 0.998);
    float3 refr_col = g_scene_color_opaque.Sample(refr_uv).rgb;

    float bg_d = g_scene_depth_rev_z.Sample(suv).r;
    float depth_delta = max((input.clip_pos.z - bg_d) * 35.0, 0.0);
    float beer = exp(-depth_delta * absorption * 0.45);

    // Deep vs shallow turquoise tint + wave crest SSS.
    float3 deep_col = mat.base_color_factor.rgb * float3(0.06, 0.24, 0.34);
    float3 shallow_col = mat.base_color_factor.rgb * float3(0.14, 0.58, 0.62);
    float3 water_body = lerp(deep_col, shallow_col, beer);
    float3 under = lerp(water_body, refr_col * lerp(float3(0.35, 0.65, 0.72), float3(1.0, 1.0, 1.0), beer), beer * 0.78);

    // Sky reflection + sun specular glint (warm sunset reflection at low sun elevation).
    float day_f = smoothstep(-0.14, 0.25, L.y);
    float twi_f = exp(-pow((L.y - 0.05) / 0.14, 2.0));
    float3 sky_refl = lerp(float3(0.03, 0.06, 0.14), float3(0.32, 0.62, 0.96), day_f);
    sky_refl = lerp(sky_refl, float3(1.15, 0.36, 0.14), twi_f * 0.78);
    float3 H = normalize(V + L);
    float glint = pow(max(dot(N, H), 0.0), 96.0) * g_frame.sun_dir_intensity.w * 2.4;
    float sss = pow(clamp(dot(V, -L + N * 0.4), 0.0, 1.0), 3.0) * 0.42 * (0.2 + 0.8 * input.wave_foam);

    float foam = clamp(input.wave_foam * foam_boost * 0.55, 0.0, 1.0);
    float alpha = 0.84;

    if (is_waterfall > 0.5) {
        float streaks = 0.55 + 0.45 * sin(input.uv.x * 36.0 + sin(input.uv.y * 8.0 + time_s * 3.0));
        float splash = smoothstep(0.18, 0.0, input.uv.y) * 0.85;
        foam = clamp(streaks * 0.72 + splash, 0.0, 1.0);
        alpha = 0.76 + 0.20 * foam;
    }

    float3 col = lerp(under, sky_refl, fresnel * 0.72) + float3(0.12, 0.72, 0.68) * sss + float3(glint, glint * 0.95, glint * 0.88);
    col = lerp(col, float3(0.92, 0.96, 1.0) * (0.35 + 0.65 * day_f), foam * 0.78);
    return float4(col, alpha);
}
