#include "../common/bindless.slang"

// True StoneAge GPU-instanced Foliage & Grass rotational cantilever-wind G-Buffer pass.
// Matches `render_grass.glsl`:
//   - Rotational cantilever bend around object pivot in (wind_axis, up) and (wind_perp, up)
//   - Exact previous-frame wind velocity for ghost-free TAA
//   - Bayer 4x4 near-camera dither fade
//   - Soft root-to-tip ambient occlusion + upward-biased normal blending
//   surface_params_0.x = alpha cutoff (default 0.35)
//   surface_params_0.y = bound height meters (default 0.65 for grass, ~4.0 for trees)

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
    float3 pos_cr        : TEXCOORD4;
    float height_ratio   : TEXCOORD5;
    nointerpolation uint mat_idx : TEXCOORD6;
    nointerpolation float bound_h : TEXCOORD7;
};

float3 eval_cantilever_offset(
    float3 local_pos,
    float3 pivot_world,
    float bound_h,
    float wind_time
) {
    float wind_strength = max(g_frame.wind_dir_strength.w, 0.02);
    float h_above = max(local_pos.y, 0.0);
    if (h_above <= 0.001 || wind_strength <= 0.001) {
        return float3(0.0, 0.0, 0.0);
    }

    float height_ratio = saturate(h_above / max(bound_h, 0.1));
    float root_pin = smoothstep(0.0, 0.25, height_ratio);
    float bend_factor = root_pin * (0.35 + 0.65 * height_ratio);

    float2 raw_wd = g_frame.wind_dir_strength.xz;
    float wd_len = length(raw_wd);
    float2 wd = (wd_len > 0.001) ? (raw_wd / wd_len) : float2(1.0, 0.0);
    float3 wind_axis = float3(wd.x, 0.0, wd.y);
    float3 wind_perp = float3(-wd.y, 0.0, wd.x);

    float sway_freq = 1.0 / (1.0 + bound_h * 0.14);
    float ang_stiff = 0.38 / (1.0 + pow(max(bound_h, 0.1), 0.85) * 0.95);
    float max_tilt = min(ang_stiff * wind_strength * 1.4, 0.65);

    float obj_phase = dot(pivot_world.xz, float2(0.41, 0.67));
    float gust_wave = sin(wind_time * 1.35 * sway_freq - dot(pivot_world.xz, wd) * 0.18 + obj_phase);
    float lat_wave = sin(wind_time * 1.95 * sway_freq + dot(pivot_world.xz, wind_perp.xz) * 0.22 + obj_phase * 1.7);
    float gust_env = 0.65 + 0.35 * sin(wind_time * 0.55 * sway_freq - dot(pivot_world.xz, wd) * 0.10);

    float theta_w = (0.35 + 0.65 * gust_wave) * gust_env * max_tilt * bend_factor;
    float theta_p = (lat_wave * 0.25) * max_tilt * bend_factor;

    float r_w = dot(local_pos, wind_axis);
    float r_p = dot(local_pos, wind_perp);
    float r_y = local_pos.y;

    float cw = cos(theta_w);
    float sw = sin(theta_w);
    float r_w1 = r_w * cw + r_y * sw;
    float r_y1 = -r_w * sw + r_y * cw;

    float cp = cos(theta_p);
    float sp = sin(theta_p);
    float r_p2 = r_p * cp + r_y1 * sp;
    float r_y2 = -r_p * sp + r_y1 * cp;

    float3 rotated = wind_axis * r_w1 + float3(0.0, r_y2, 0.0) + wind_perp * r_p2;
    return rotated - local_pos;
}

float bayer4x4_threshold(int2 p) {
    static const float bayer[16] = {
         0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
        12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
         3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
        15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0
    };
    return bayer[(p.y & 3) * 4 + (p.x & 3)];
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

    float t_cur = g_frame.camera_world_pos_time.w;
    float t_prev = t_cur - (1.0 / 60.0);
    float bound_h = (mat.surface_params_0.y > 0.05) ? mat.surface_params_0.y : 0.65;

    float3 pivot_cr = transform_cam_rel_pos(inst.camera_relative_model, float3(0.0, 0.0, 0.0));
    float3 pivot_world = pivot_cr + g_frame.camera_world_pos_time.xyz;

    float3 local_cur = input.position + eval_cantilever_offset(input.position, pivot_world, bound_h, t_cur);
    float3 local_prev = input.position + eval_cantilever_offset(input.position, pivot_world, bound_h, t_prev);

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, local_cur);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, local_prev);

    VertexOutput o;
    o.cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    o.prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));
    o.clip_pos = o.cur_clip;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.uv = input.uv;
    o.pos_cr = cur_pos;
    o.height_ratio = saturate(max(input.position.y, 0.0) / max(bound_h, 0.1));
    o.mat_idx = inst.mesh_material_skin.x;
    o.bound_h = bound_h;
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    float cam_dist = length(input.pos_cr);
    if (cam_dist < 1.8) {
        float fade = smoothstep(0.45, 1.8, cam_dist);
        if (fade <= bayer4x4_threshold(int2(input.clip_pos.xy))) {
            discard;
        }
    }

    MaterialDataGpu mat = g_materials[input.mat_idx];
    float4 tex = sample_bindless(mat.textures_0.x, input.uv);
    float cutoff = (mat.surface_params_0.x > 0.01) ? mat.surface_params_0.x : 0.35;
    if (tex.a < cutoff) {
        discard;
    }

    // Soft root-to-tip shading & upward-biased normal blend so grass sits naturally in turf while pines keep 3D volume.
    float root_ao = lerp(0.48, 1.08, input.height_ratio);
    float3 albedo = mat.base_color_factor.rgb * tex.rgb * root_ao;
    float up_bias = (input.bound_h > 1.5) ? 0.14 : 0.32;
    float3 n_soft = normalize(lerp(normalize(input.world_normal), float3(0.0, 1.0, 0.0), up_bias));
    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, 0.0, clamp(mat.pbr_shading.x, 0.42, 0.85), 0.0, n_soft, n_soft, SHADING_FOLIAGE, vel);
}
