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

float3 eval_shadow_wind(float3 local_pos, float t, float phase_seed) {
    float2 wind_dir = normalize(g_frame.wind_dir_strength.xz + float2(1e-4, 0.0));
    float freq = max(g_frame.wind_dir_strength.y, 0.25);
    float strength = max(g_frame.wind_dir_strength.w, 0.02);
    float h = saturate(local_pos.y * 0.85);
    float flex = h * h;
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
    float3 local_pos = input.position;
    if (g_shadow_pc.flags.z > 0.5) {
        float phase = float(inst.draw_cmd_template.w & 1023u) * 0.37;
        local_pos += eval_shadow_wind(local_pos, g_frame.camera_world_pos_time.w, phase);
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
        float cutoff = (mat.surface_params_0.x > 0.01) ? mat.surface_params_0.x : 0.4;
        if (tex.a < cutoff) {
            discard;
        }
    }
}
