#include "../common/bindless.slang"

// Unified Static CSM (Ortho) + DPSM (Dual-Paraboloid Point Shadow) depth shader.
// Note: uses separate push constant layout matching `ShadowDepthPc` (96B <= 128B).
// Standard [0..1] depth (`CompareOp::LESS_OR_EQUAL`, clear 1.0).

struct ShadowDepthPc {
    float4x4 light_vp;       // 64B (used when dpsm_pos_inv_rad.w == 0)
    float4 dpsm_pos_inv_rad; // 16B: xyz=cam-rel light pos, w=1/radius (0 for CSM)
    float4 flags;            // 16B: x=hemi_sign(+1/-1), y=alpha_test(0/1), z=wind_flag(0/1), w=pad
};

[[vk::push_constant]]
ShadowDepthPc g_shadow_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float2 uv       : TEXCOORD0;
    float  hemi_z   : TEXCOORD1;
    nointerpolation uint mat_idx : TEXCOORD2;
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

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    float3 local_pos = input.position;
    if (g_shadow_pc.flags.z > 0.5) {
        MaterialDataGpu mat = g_materials[inst.mesh_material_skin.x];
        float bound_h = (mat.surface_params_0.y > 0.05) ? mat.surface_params_0.y : 0.65;
        float3 pivot_cr = transform_cam_rel_pos(inst.camera_relative_model, float3(0.0, 0.0, 0.0));
        float3 pivot_world = pivot_cr + g_frame.camera_world_pos_time.xyz;
        local_pos += eval_cantilever_offset(local_pos, pivot_world, bound_h, g_frame.camera_world_pos_time.w);
    }
    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, local_pos);

    VertexOutput o;
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    if (g_shadow_pc.dpsm_pos_inv_rad.w > 1e-5) {
        float3 lv = pos_cr - g_shadow_pc.dpsm_pos_inv_rad.xyz;
        float dist = length(lv);
        float3 dir = lv / max(dist, 1e-4);
        float z_h = dir.z * g_shadow_pc.flags.x;
        float denom = 1.0 + max(z_h, -0.92);
        float lin_d = clamp(dist * g_shadow_pc.dpsm_pos_inv_rad.w, 0.0, 1.0);
        o.clip_pos = float4(dir.x / denom, dir.y / denom, lin_d, 1.0);
        o.hemi_z = z_h;
    } else {
        o.clip_pos = mul(g_shadow_pc.light_vp, float4(pos_cr, 1.0));
        o.hemi_z = 1.0;
    }
    return o;
}

[shader("fragment")]
void fs_main(VertexOutput input) {
    if (input.hemi_z < -0.05) {
        discard;
    }
    if (g_shadow_pc.flags.y > 0.5) {
        MaterialDataGpu mat = g_materials[input.mat_idx];
        float4 tex = sample_bindless(mat.textures_0.x, input.uv);
        float cutoff = (mat.surface_params_0.x > 0.01) ? mat.surface_params_0.x : 0.35;
        if (tex.a < cutoff) {
            discard;
        }
    }
}
