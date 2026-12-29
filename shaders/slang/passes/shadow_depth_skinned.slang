#include "../common/bindless.slang"

// Unified Skinned CSM (Ortho) + DPSM (Dual-Paraboloid Point Shadow) depth shader.
// Note: standard [0..1] depth (`CompareOp::LESS_OR_EQUAL`, clear 1.0).

struct ShadowDepthPc {
    float4x4 light_vp;       // 64B
    float4 dpsm_pos_inv_rad; // 16B: xyz=cam-rel light pos, w=1/radius (0 for CSM)
    float4 flags;            // 16B: x=hemi_sign, y=alpha_test, z=wind_flag, w=pad
};

[[vk::push_constant]]
ShadowDepthPc g_shadow_pc;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
    [[vk::location(4)]] uint4  joints   : BLENDINDICES;
    [[vk::location(5)]] float4 weights  : BLENDWEIGHT;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float  hemi_z   : TEXCOORD0;
};

float4x4 eval_skin_curr(uint base_offset, uint4 j, float4 w) {
    return g_curr_bones[base_offset + j.x] * w.x
         + g_curr_bones[base_offset + j.y] * w.y
         + g_curr_bones[base_offset + j.z] * w.z
         + g_curr_bones[base_offset + j.w] * w.w;
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    uint inst_idx = base_instance + instance_id;
    InstanceDataGpu inst = g_instances[inst_idx];
    uint bone_offset = inst.mesh_material_skin.y;
    float4x4 sc = eval_skin_curr(bone_offset, input.joints, input.weights);
    float3 local_cur = mul(sc, float4(input.position, 1.0)).xyz;
    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, local_cur);

    VertexOutput o;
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
}
