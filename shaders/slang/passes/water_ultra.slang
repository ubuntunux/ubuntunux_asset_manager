#include "../common/bindless.slang"

// Unified Ultra Ocean / Lake / River / Waterfall shader consuming:
//  - True 2D Butterfly IFFT displacement & Jacobian foam
//  - Real slope-variance wave normal
//  - SceneColorOpaqueCopy refraction & Beer-Lambert depth absorption
//  - Animated dual-layer chromatic underwater Caustics
//  - Dynamic IBL cubemap reflections + sun glint + crest SSS

[[vk::binding(0, 1)]] Sampler2D g_ocean_disp_foam;
[[vk::binding(1, 1)]] Sampler2D g_ocean_normal_var;
[[vk::binding(2, 1)]] Sampler2D g_scene_color_opaque;
[[vk::binding(3, 1)]] Sampler2D g_scene_depth_rev_z;
[[vk::binding(4, 1)]] SamplerCube g_ibl_prefilter;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VertexOutput {
    float4 clip_pos    : SV_Position;
    float3 world_cr    : TEXCOORD0;
    float3 world_n     : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    nointerpolation uint mat_idx : TEXCOORD3;
    float wave_foam    : TEXCOORD4;
};

float caustic_pattern(float2 p, float t) {
    float2 p0 = p * 2.4 + float2(t * 0.42, -t * 0.28);
    float2 p1 = p * 3.1 - float2(t * 0.31, t * 0.37);
    float w0 = sin(p0.x + sin(p0.y * 1.4 + t)) * cos(p0.y + cos(p0.x * 1.2 - t * 0.7));
    float w1 = sin(p1.y - sin(p1.x * 1.5 - t * 0.9)) * cos(p1.x + cos(p1.y * 1.3 + t * 0.6));
    float c = abs(w0 + w1) * 0.5;
    return pow(saturate(1.0 - c), 4.0);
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
    float flow_spd = mat.surface_params_0.x;
    float is_waterfall = mat.surface_params_0.y;
    float ocean_on = mat.extra_params.y;

    float2 flow_uv = input.uv + float2(0.0, time_s * flow_spd * (is_waterfall > 0.5 ? 1.8 : 0.06));
    float4 disp = g_ocean_disp_foam.SampleLevel(flow_uv, 0.0);

    float3 local_pos = input.position;
    if (is_waterfall > 0.5) {
        local_pos.z += sin(input.uv.y * 14.0 - time_s * 5.2) * 0.09;
    } else if (ocean_on > 0.5) {
        local_pos += float3(disp.x * 0.40, disp.y * 0.95, disp.z * 0.40);
    }

    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, local_pos);
    VertexOutput o;
    o.clip_pos = mul(g_frame.view_proj_cam_rel, float4(pos_cr, 1.0));
    o.world_cr = pos_cr;
    o.world_n = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.uv = flow_uv;
    o.mat_idx = inst.mesh_material_skin.x;
    o.wave_foam = disp.w;
    return o;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    if (mat.extra_params.y < 0.25) {
        discard;
    }
    float is_waterfall = mat.surface_params_0.y;
    float absorption = max(mat.surface_params_0.z, 0.25);
    float foam_boost = max(mat.surface_params_0.w, 0.5);
    float caustics_str = mat.extra_params.x;
    float time_s = g_frame.camera_world_pos_time.w;

    float4 n_var = g_ocean_normal_var.Sample(input.uv);
    float3 fft_n = normalize(n_var.xyz);
    float slope_var = saturate(n_var.w);
    float3 N = (is_waterfall > 0.5)
        ? normalize(input.world_n)
        : normalize(lerp(input.world_n, fft_n, 0.85));

    float3 V = normalize(-input.world_cr);
    float3 L = normalize(g_frame.sun_dir_intensity.xyz);
    float ndv = max(dot(N, V), 0.001);
    float fresnel = 0.03 + 0.97 * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.5);

    float2 suv = clamp(input.clip_pos.xy * g_frame.screen_size_inv.zw, 0.002, 0.998);
    float2 refr_uv = clamp(suv + N.xz * (is_waterfall > 0.5 ? 0.008 : 0.022), 0.002, 0.998);
    float3 refr_col = g_scene_color_opaque.Sample(refr_uv).rgb;

    float bg_d = g_scene_depth_rev_z.Sample(suv).r;
    float depth_delta = max((input.clip_pos.z - bg_d) * 42.0, 0.0);
    float beer = exp(-depth_delta * absorption * 0.42);

    // Dual-layer chromatic underwater caustics focused onto refracted seabed.
    float3 caustics = float3(0.0);
    if (is_waterfall < 0.5 && caustics_str > 0.01) {
        float2 c_uv = input.world_cr.xz * 0.65 + N.xz * 0.35;
        float cr = caustic_pattern(c_uv + float2(0.03, 0.0), time_s);
        float cg = caustic_pattern(c_uv, time_s);
        float cb = caustic_pattern(c_uv - float2(0.03, 0.0), time_s);
        float mask = smoothstep(0.0, 0.25, beer) * smoothstep(0.02, 0.35, depth_delta);
        caustics = float3(cr, cg, cb) * mask * caustics_str * 1.45 * max(g_frame.sun_dir_intensity.w * 0.45, 0.2);
    }

    float3 deep_col = mat.base_color_factor.rgb * float3(0.04, 0.20, 0.34);
    float3 shallow_col = mat.base_color_factor.rgb * float3(0.12, 0.56, 0.64);
    float3 water_body = lerp(deep_col, shallow_col, beer);
    float3 under = lerp(water_body, (refr_col + caustics) * lerp(float3(0.32, 0.68, 0.78), float3(1.0), beer), beer * 0.85);

    // Dynamic cubemap IBL reflection modulated by IFFT slope variance.
    float3 refl = reflect(-V, N);
    float3 ibl_refl = g_ibl_prefilter.SampleLevel(refl, slope_var * 3.5).rgb;
    float day_f = smoothstep(-0.14, 0.25, L.y);
    float3 H = normalize(V + L);
    float spec_exp = lerp(160.0, 42.0, slope_var);
    float glint = pow(max(dot(N, H), 0.0), spec_exp) * g_frame.sun_dir_intensity.w * 2.8;
    float sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 3.0) * 0.48 * (0.2 + 0.8 * input.wave_foam);

    float shoreline = smoothstep(0.32, 0.0, depth_delta) * 0.65;
    float foam = saturate(input.wave_foam * foam_boost * 0.58 + shoreline);
    float alpha = 0.88;

    if (is_waterfall > 0.5) {
        float streaks = 0.52 + 0.48 * sin(input.uv.x * 40.0 + sin(input.uv.y * 9.0 + time_s * 3.4));
        float splash = smoothstep(0.20, 0.0, input.uv.y) * 0.88;
        foam = saturate(streaks * 0.74 + splash);
        alpha = 0.78 + 0.20 * foam;
    }

    float3 col = lerp(under, ibl_refl, fresnel * 0.82)
               + float3(0.10, 0.72, 0.68) * sss
               + float3(glint, glint * 0.94, glint * 0.86);
    col = lerp(col, float3(0.94, 0.97, 1.0) * (0.35 + 0.65 * day_f), foam * 0.82);
    return float4(col, alpha);
}
