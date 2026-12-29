#include "../common/bindless.slang"

// Unified 2D-IFFT Ocean / Lake / River / Waterfall Forward Translucent Shader (`StoneAge Ultra`).
// Consumes Global Set 0 bindless tables + Set 1:
//   0: ocean_disp_foam (RGBA16F: xyz=disp, w=jacobian foam)
//   1: scene_color_opaque (RGBA16F linear HDR opaque lit scene)
//   2: scene_depth_rev_z (D32F Reversed-Z scene depth)
//   3: ocean_normal_var (RGBA16F: rgb=normal*0.5+0.5, a=slope_variance)
//   4: ibl_prefilter (SamplerCube mipmapped sky/env reflection)

[[vk::binding(0, 1)]] Sampler2D g_ocean_disp_foam;
[[vk::binding(1, 1)]] Sampler2D g_scene_color_opaque;
[[vk::binding(2, 1)]] Sampler2D g_scene_depth_rev_z;
[[vk::binding(3, 1)]] Sampler2D g_ocean_normal_var;
[[vk::binding(4, 1)]] SamplerCube g_ibl_prefilter;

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
    float flow_spd = max(mat.surface_params_0.x, 0.2);
    float is_waterfall = mat.surface_params_0.y;
    float is_refractive_solid = mat.surface_params_1.x; // > 0.5 for crystal/glass pillars

    float2 flow_uv = input.uv * 2.5 + float2(time_s * 0.012, time_s * flow_spd * (is_waterfall > 0.5 ? 0.65 : 0.025));
    float4 disp = g_ocean_disp_foam.SampleLevel(flow_uv, 0.0);

    float3 local_pos = input.position;
    if (is_refractive_solid < 0.5) {
        if (is_waterfall > 0.5) {
            local_pos.z += sin(input.uv.y * 12.0 - time_s * 5.0) * 0.08;
        } else {
            local_pos += float3(disp.x * 0.42, disp.y * 0.78, disp.z * 0.42);
        }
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
    float foam_boost = max(mat.surface_params_0.w, 0.6);
    float is_refractive_solid = mat.surface_params_1.x;
    float time_s = g_frame.camera_world_pos_time.w;

    float3 V = normalize(-input.world_cr);
    float3 L = normalize(g_frame.sun_dir_intensity.xyz);
    float2 suv = clamp(input.clip_pos.xy * g_frame.screen_size_inv.zw, 0.002, 0.998);

    // Refractive crystal/glass solid archetype (uses Opaque SceneColor Copy directly).
    if (is_refractive_solid > 0.5) {
        float3 N = normalize(input.world_n);
        float ndv = max(dot(N, V), 0.001);
        float fresnel = 0.06 + 0.94 * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.0);
        float2 refr_uv = clamp(suv + N.xz * 0.032, 0.002, 0.998);
        float3 bg = g_scene_color_opaque.Sample(refr_uv).rgb * mat.base_color_factor.rgb * 1.25;
        float3 refl = g_ibl_prefilter.SampleLevel(reflect(-V, N), 0.0).rgb;
        float3 H = normalize(V + L);
        float spec = pow(max(dot(N, H), 0.0), 128.0) * g_frame.sun_dir_intensity.w * 3.0;
        float3 col = lerp(bg, refl, fresnel * 0.8) + float3(spec) + mat.emissive_factor_intensity.rgb * mat.emissive_factor_intensity.w;
        return float4(col, 0.72 + 0.24 * fresnel);
    }

    // 2D IFFT wave normal + slope variance (multi-scale micro-ripple blend).
    float4 nv0 = g_ocean_normal_var.Sample(input.uv);
    float4 nv1 = g_ocean_normal_var.Sample(input.uv * 2.13 + float2(time_s * 0.02, -time_s * 0.015));
    float3 n_wave = normalize((nv0.xyz * 2.0 - 1.0) + (nv1.xyz * 2.0 - 1.0) * 0.45);
    float slope_var = saturate((nv0.a + nv1.a) * 0.5);
    float3 N = normalize(lerp(input.world_n, n_wave, is_waterfall > 0.5 ? 0.15 : 0.82));

    float ndv = max(dot(N, V), 0.001);
    float fresnel = 0.02 + 0.98 * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);

    // Snell screen-space refraction over opaque HDR scene color.
    float2 refr_uv = clamp(suv + N.xz * 0.024 * (is_waterfall > 0.5 ? 0.4 : 1.0), 0.002, 0.998);
    float bg_d = g_scene_depth_rev_z.Sample(suv).r;
    float depth_delta = max((input.clip_pos.z - bg_d) * 55.0, 0.0);
    // Avoid pulling above-water silhouette edges into refraction.
    float bg_d_refr = g_scene_depth_rev_z.Sample(refr_uv).r;
    if (bg_d_refr > input.clip_pos.z) {
        refr_uv = suv;
    }
    float3 refr_col = g_scene_color_opaque.Sample(refr_uv).rgb;

    // Beer-Lambert wavelength-dependent absorption (red absorbs fastest -> turquoise shallows).
    float3 sigma = float3(0.42, 0.11, 0.075) * absorption;
    float3 transmittance = exp(-depth_delta * sigma);
    float beer = exp(-depth_delta * absorption * 0.35);

    float day_f = smoothstep(-0.14, 0.25, L.y);
    float3 deep_col = mat.base_color_factor.rgb * float3(0.025, 0.13, 0.22) * (0.28 + 0.72 * day_f);
    float3 shallow_col = mat.base_color_factor.rgb * float3(0.09, 0.48, 0.54) * (0.3 + 0.7 * day_f);
    float3 water_body = lerp(deep_col, shallow_col, beer);
    float3 under = water_body * (1.0 - transmittance) + refr_col * transmittance;

    // Dynamic IBL cubemap sky/cloud reflection + roughness-modulated by IFFT slope variance.
    float3 refl_dir = reflect(-V, N);
    refl_dir.y = max(refl_dir.y, 0.02);
    float3 sky_refl = g_ibl_prefilter.SampleLevel(refl_dir, slope_var * 2.5).rgb;

    // Slope-variance aware GGX sun glint.
    float3 H = normalize(V + L);
    float spec_exp = lerp(240.0, 38.0, slope_var);
    float glint = pow(max(dot(N, H), 0.0), spec_exp) * g_frame.sun_dir_intensity.w * 3.8 * smoothstep(-0.05, 0.15, L.y);
    float sss = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0) * 0.52 * (0.25 + 0.75 * input.wave_foam) * day_f;

    // Jacobian crest foam + shoreline contact foam.
    float shore_foam = (1.0 - smoothstep(0.0, 0.65, depth_delta)) * (0.55 + 0.45 * sin(time_s * 2.2 - depth_delta * 16.0));
    float foam = clamp(input.wave_foam * foam_boost * 0.58 + shore_foam * 0.85, 0.0, 1.0);
    float alpha = clamp(0.86 + foam * 0.14, 0.0, 1.0);

    if (is_waterfall > 0.5) {
        float streaks = 0.55 + 0.45 * sin(input.uv.x * 36.0 + sin(input.uv.y * 8.0 + time_s * 3.0));
        float splash = smoothstep(0.18, 0.0, input.uv.y) * 0.85;
        foam = clamp(streaks * 0.72 + splash, 0.0, 1.0);
        alpha = 0.76 + 0.20 * foam;
    }

    float3 col = lerp(under, sky_refl, fresnel * 0.82)
               + float3(0.08, 0.62, 0.60) * sss
               + float3(1.0, 0.94, 0.84) * glint;
    col = lerp(col, float3(0.92, 0.96, 1.0) * (0.28 + 0.72 * day_f), foam * 0.78);
    return float4(clamp(col, float3(0.0), float3(24.0)), alpha);
}
