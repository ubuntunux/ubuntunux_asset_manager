#include "../common/bindless.slang"

// Static + Procedural Skinned Depth Raster for 4-Cascade CSM (2x2) & Point-Light DPSM (4x2).
// Matches `Arena.hs` 32-byte vertex layout (pos3, normal3, uv2).
// When `skinned_flag != 0` and `inst.mesh_material_skin.y > 0`, deforms via `g_curr_bones`
// using height-weighted limb/torso blending identical to `gbuffer_skinned_ultra.slang`.

struct ShadowDepthPc {
    float4x4 light_view_proj; // 64B: ortho matrix for CSM cascade
    float4 dpsm_pos_radius;   // 16B: xyz = cam-rel point light pos, w = radius
    uint mode_and_hemi;       // 4B: 0 = CSM ortho, 1 = DPSM front (+Z), 2 = DPSM back (-Z)
    uint skinned_flag;        // 4B: 0 = static, 1 = use g_curr_bones
    uint pad0;                // 4B
    uint pad1;                // 4B
}; // 96B <= 128B

[[vk::push_constant]]
ShadowDepthPc g_sd_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float hemi_z    : TEXCOORD0;
};

float3 apply_ultra_bone_deform(uint skin_offset, float3 pos, bool use_curr) {
    float h = saturate(pos.y * 0.45);
    float w_limb = saturate((abs(pos.x) - 0.12) * 3.0);
    float w_root = 1.0 - max(h * 0.7, w_limb * 0.6);
    float w_torso = h * (1.0 - w_limb);
    float w_arm = w_limb * (0.4 + 0.6 * h);
    float sum_w = max(w_root + w_torso + w_arm, 1e-4);
    uint b_arm = (pos.x < 0.0) ? 2u : 3u;
    if (use_curr) {
        float4x4 m = (g_curr_bones[skin_offset + 0u] * w_root
                    + g_curr_bones[skin_offset + 1u] * w_torso
                    + g_curr_bones[skin_offset + b_arm] * w_arm) / sum_w;
        return mul(m, float4(pos, 1.0)).xyz;
    } else {
        float4x4 m = (g_prev_bones[skin_offset + 0u] * w_root
                    + g_prev_bones[skin_offset + 1u] * w_torso
                    + g_prev_bones[skin_offset + b_arm] * w_arm) / sum_w;
        return mul(m, float4(pos, 1.0)).xyz;
    }
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    uint skin_off = inst.mesh_material_skin.y;
    float3 local_pos = input.position;
    if (g_sd_pc.skinned_flag != 0u && skin_off > 0u) {
        local_pos = apply_ultra_bone_deform(skin_off, local_pos, true);
    }
    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, local_pos);

    VertexOutput o;
    if (g_sd_pc.mode_and_hemi == 0u) {
        o.clip_pos = mul(g_sd_pc.light_view_proj, float4(pos_cr, 1.0));
        o.hemi_z = 1.0;
    } else {
        float3 L = pos_cr - g_sd_pc.dpsm_pos_radius.xyz;
        if (g_sd_pc.mode_and_hemi == 2u) {
            L.z = -L.z;
        }
        float len = length(L);
        float3 d = L / max(len, 1e-5);
        float denom = max(d.z + 1.0, 0.05);
        float2 p_xy = d.xy / denom;
        float rad = max(g_sd_pc.dpsm_pos_radius.w, 0.1);
        float rev_z = 1.0 - clamp(len / rad, 0.0, 1.0);
        o.clip_pos = float4(p_xy, rev_z, 1.0);
        o.hemi_z = d.z + 0.15;
    }
    return o;
}

[shader("fragment")]
void fs_main(VertexOutput input) {
    if (g_sd_pc.mode_and_hemi != 0u && input.hemi_z < 0.0) {
        discard;
    }
}
