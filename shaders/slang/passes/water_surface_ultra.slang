#include "../common/bindless.slang"

// Shared Localized Water / Waterfall / Refractive Crystal Solid Shader (`StoneAge Ultra`).
// Shares exact Set 1 10-binding descriptor layout with `ocean_projected.slang` and reads
// cascades 2 & 3 (`28m` + `2m`) from the 4-layer mipmapped FFT ocean arrays where
// `g_ocean_normal_var` stores `(sx, sz, sx^2, sz^2)`.

struct OceanUniform {
    float4x4 inv_view_proj_cam_rel;
    float4 prev_cam_delta_and_sea;
    float4 cascade_sizes;
    float4 sun_color_and_coverage;
    float4 moon_dir_and_intensity;
    float4 ocean_params_0;
    float4 ocean_params_1;
    uint4 ocean_flags;
    float4 fog_tint_start;
    float4 near_far_and_pad;
};

struct ShadowUniform {
    float4x4 csm_vp[4];
    float4 csm_splits;
    float4 csm_texel_sizes;
    float4 dpsm_lights[8];
    uint4 shadow_flags;
};

[[vk::binding(0, 1)]] Sampler2DArray g_ocean_disp_foam;
[[vk::binding(1, 1)]] Sampler2D g_scene_color_opaque;
[[vk::binding(2, 1)]] Sampler2D g_scene_depth_rev_z;
[[vk::binding(3, 1)]] Sampler2DArray g_ocean_normal_var;
[[vk::binding(4, 1)]] SamplerCube g_ibl_prefilter;
[[vk::binding(5, 1)]] ConstantBuffer<OceanUniform> u_ocean;
[[vk::binding(6, 1)]] ConstantBuffer<ShadowUniform> u_shd;
[[vk::binding(7, 1)]] Sampler2DArray g_csm_shadow;
[[vk::binding(8, 1)]] Sampler3D g_froxel_integrated;
[[vk::binding(9, 1)]] SamplerCube g_ibl_irradiance;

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
    float2 base_uv     : TEXCOORD5;
};

struct WaterFragOut {
    float4 color    : SV_Target0;
    float2 velocity : SV_Target1;
};

float2 hash22(float2 p) {
    float3 p3 = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.xx + p3.yz) * p3.zy);
}

float voronoi_edge(float2 p, float phase) {
    float2 n = floor(p);
    float2 f = frac(p);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 o = 0.5 + 0.42 * sin(phase + 6.2831853 * hash22(n + g));
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) { f2 = f1; f1 = d; }
            else if (d < f2) { f2 = d; }
        }
    }
    return smoothstep(0.24, 0.02, sqrt(f2) - sqrt(f1));
}

float3 reconstruct_cam_rel(float2 uv, float depth_rev_z) {
    float4 clip = float4(uv * 2.0 - 1.0, depth_rev_z, 1.0);
    float4 wp = mul(u_ocean.inv_view_proj_cam_rel, clip);
    return wp.xyz / max(abs(wp.w), 1e-6);
}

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
    float is_refractive_solid = mat.surface_params_1.x;

    float2 flow_uv = input.uv * 2.0 + float2(time_s * 0.012, time_s * flow_spd * (is_waterfall > 0.5 ? 0.65 : 0.025));
    float4 disp2 = g_ocean_disp_foam.SampleLevel(float3(flow_uv, 2.0), 0.0);
    float4 disp3 = g_ocean_disp_foam.SampleLevel(float3(flow_uv * 2.4, 3.0), 0.0);
    float4 disp = disp2 * 0.72 + disp3 * 0.28;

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
    o.base_uv = input.uv;
    return o;
}

[shader("fragment")]
WaterFragOut fs_main(VertexOutput input) {
    WaterFragOut out_f;
    out_f.velocity = float2(0.0, 0.0);

    MaterialDataGpu mat = g_materials[input.mat_idx];
    float is_waterfall = mat.surface_params_0.y;
    float absorption = max(mat.surface_params_0.z, 0.25);
    float foam_boost = max(mat.surface_params_0.w, 0.6);
    float is_refractive_solid = mat.surface_params_1.x;
    float time_s = g_frame.camera_world_pos_time.w;

    float3 V = normalize(-input.world_cr);
    float3 L = normalize(g_frame.sun_dir_intensity.xyz);
    float2 suv = clamp(input.clip_pos.xy * g_frame.screen_size_inv.zw, float2(0.002, 0.002), float2(0.998, 0.998));

    if (is_refractive_solid > 0.5) {
        float3 N = normalize(input.world_n);
        float ndv = max(dot(N, V), 0.001);
        float fresnel = 0.06 + 0.94 * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.0);
        float2 refr_uv = clamp(suv + N.xz * 0.032, float2(0.002, 0.002), float2(0.998, 0.998));
        float3 bg = g_scene_color_opaque.SampleLevel(refr_uv, 0.0).rgb * mat.base_color_factor.rgb * 1.25;
        float3 refl = g_ibl_prefilter.SampleLevel(reflect(-V, N), 0.0).rgb;
        float3 H = normalize(V + L);
        float spec = pow(max(dot(N, H), 0.0), 128.0) * g_frame.sun_dir_intensity.w * 3.0;
        float3 col = lerp(bg, refl, fresnel * 0.8) + float3(spec, spec, spec) + mat.emissive_factor_intensity.rgb * mat.emissive_factor_intensity.w;
        out_f.color = float4(col, 0.72 + 0.24 * fresnel);
        return out_f;
    }

    // Read `(sx, sz, sx^2, sz^2)` from cascades 2 (28m) and 3 (2m).
    float4 nv2 = g_ocean_normal_var.Sample(float3(input.uv, 2.0));
    float4 nv3 = g_ocean_normal_var.Sample(float3(input.uv * 2.13 + float2(time_s * 0.02, -time_s * 0.015), 3.0));
    float2 slopes = nv2.xy * 0.65 + nv3.xy * 0.55;
    float slope_var = clamp(
        max((nv2.z - nv2.x * nv2.x) + (nv2.w - nv2.y * nv2.y), 0.0)
        + max((nv3.z - nv3.x * nv3.x) + (nv3.w - nv3.y * nv3.y), 0.0),
        0.0,
        1.0
    );
    float3 n_wave = normalize(float3(-slopes.x, 1.0, -slopes.y));
    float3 N = normalize(lerp(input.world_n, n_wave, is_waterfall > 0.5 ? 0.20 : 0.85));

    float ndv = max(dot(N, V), 0.001);
    float fresnel = 0.02 + 0.98 * pow(clamp(1.0 - ndv, 0.0, 1.0), 5.0);

    // Exact 3D scene distance delta behind water/waterfall.
    float surf_dist = length(input.world_cr);
    float bg_d = g_scene_depth_rev_z.SampleLevel(suv, 0.0).r;
    float depth_delta = (bg_d > 1e-5) ? max(length(reconstruct_cam_rel(suv, bg_d)) - surf_dist, 0.0) : 12.0;

    float2 refr_uv = clamp(suv + N.xz * 0.022 * (is_waterfall > 0.5 ? 0.45 : 1.0), float2(0.002, 0.002), float2(0.998, 0.998));
    float bg_d_refr = g_scene_depth_rev_z.SampleLevel(refr_uv, 0.0).r;
    if (bg_d_refr > 1e-5 && length(reconstruct_cam_rel(refr_uv, bg_d_refr)) <= surf_dist) {
        refr_uv = suv;
    }
    float3 refr_col = g_scene_color_opaque.SampleLevel(refr_uv, 0.0).rgb;

    float3 sigma = float3(0.50, 0.26, 0.11) * absorption;
    float3 transmittance = exp(-depth_delta * sigma);
    float beer = exp(-depth_delta * absorption * 0.35);

    float day_f = smoothstep(-0.14, 0.25, L.y);
    float3 deep_col = mat.base_color_factor.rgb * float3(0.015, 0.095, 0.18) * (0.28 + 0.72 * day_f);
    float3 shallow_col = mat.base_color_factor.rgb * float3(0.06, 0.38, 0.46) * (0.3 + 0.7 * day_f);
    float3 water_body = lerp(deep_col, shallow_col, beer);
    float3 under = water_body * (float3(1.0, 1.0, 1.0) - transmittance) + refr_col * transmittance;

    float3 refl_dir = reflect(-V, N);
    refl_dir.y = max(refl_dir.y, 0.02);
    float3 sky_refl = g_ibl_prefilter.SampleLevel(refl_dir, slope_var * 2.5).rgb;

    float3 H = normalize(V + L);
    float spec_exp = lerp(240.0, 38.0, slope_var);
    float glint = pow(max(dot(N, H), 0.0), spec_exp) * g_frame.sun_dir_intensity.w * 3.8 * smoothstep(-0.05, 0.15, L.y);
    float sss = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0) * 0.52 * (0.25 + 0.75 * input.wave_foam) * day_f;

    float foam = 0.0;
    float alpha = 0.90;
    if (is_waterfall > 0.5) {
        float wu = saturate(input.base_uv.x);
        float wv = saturate(input.base_uv.y);
        float flow_t = time_s * max(mat.surface_params_0.x, 0.5);
        float wf1 = voronoi_edge(float2(wu * 5.2, wv * 3.4 - flow_t * 2.2), time_s * 0.9);
        float wf2 = voronoi_edge(float2(wu * 3.1 + 1.7, wv * 2.1 - flow_t * 1.45), time_s * 0.6 + 1.2);
        float streak = wf1 * 0.68 + wf2 * 0.32;
        float top_lip = exp(-pow(wv / 0.16, 2.0)) * 0.85;
        float plunge = smoothstep(0.72, 0.96, wv) * (0.65 + 0.35 * wf2);
        float edge_a = smoothstep(0.0, 0.14, wu) * smoothstep(1.0, 0.86, wu) * smoothstep(0.0, 0.06, wv) * smoothstep(1.0, 0.92, wv);
        foam = saturate(max(max(top_lip, smoothstep(0.28, 0.75, streak) * 0.82), plunge) * foam_boost);
        alpha = saturate((0.55 + 0.42 * foam) * edge_a);
    } else {
        float shore_web = voronoi_edge(input.uv * 1.4, time_s * 0.55);
        float shore_foam = (1.0 - smoothstep(0.0, 0.65, depth_delta)) * shore_web * (0.65 + 0.35 * sin(time_s * 2.0 - depth_delta * 14.0));
        foam = saturate(input.wave_foam * foam_boost * 0.55 + shore_foam * 0.92);
        alpha = saturate(0.86 + foam * 0.14);
    }

    float3 col = lerp(under, sky_refl, fresnel * 0.82)
               + float3(0.06, 0.54, 0.56) * sss
               + float3(1.0, 0.94, 0.84) * glint;
    float3 foam_col = float3(0.90, 0.95, 1.0) * (0.30 + 0.70 * day_f);
    col = lerp(col, foam_col, foam * 0.84);
    out_f.color = float4(clamp(col, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0)), alpha);
    return out_f;
}
