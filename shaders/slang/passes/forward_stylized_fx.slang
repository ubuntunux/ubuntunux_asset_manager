#include "../common/bindless.slang"

// Procedural Stylized Flame / Aura / Energy-Shield Forward Translucent Shader (`Phase 7-D`).
// Animates vertex wave ripples, Fresnel rim glow, and scrolling energy bands.

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float3 world_cr : TEXCOORD0;
    float3 world_n  : TEXCOORD1;
    float2 uv       : TEXCOORD2;
    nointerpolation uint mat_idx : TEXCOORD3;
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

    float t = g_frame.camera_world_pos_time.w;
    float amp = max(mat.surface_params_0.x, 0.04);
    float freq = max(mat.surface_params_0.y, 4.0);
    float wave = sin(input.position.y * freq - t * 6.2 + input.position.x * 3.1) * amp;
    float3 pos_local = input.position + input.normal * wave;

    float3 pos_cr = transform_cam_rel_pos(inst.camera_relative_model, pos_local);
    float3 n_cr = transform_cam_rel_dir(inst.camera_relative_model, input.normal);

    VertexOutput o;
    o.clip_pos = mul(g_frame.view_proj_cam_rel, float4(pos_cr, 1.0));
    o.world_cr = pos_cr;
    o.world_n = n_cr;
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    return o;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float t = g_frame.camera_world_pos_time.w;

    float3 N = normalize(input.world_n);
    float3 V = normalize(-input.world_cr);
    float rim = pow(clamp(1.0 - abs(dot(N, V)), 0.0, 1.0), 2.2);

    float scroll = 0.55 + 0.45 * sin(input.uv.y * 18.0 - t * 5.4 + sin(input.uv.x * 12.0 + t * 2.0));
    float energy = clamp(rim * 1.15 + scroll * 0.48, 0.0, 1.0);
    float3 base = mat.emissive_factor_intensity.rgb * max(mat.emissive_factor_intensity.w, 1.0);
    float3 tint = mat.base_color_factor.rgb;

    float3 col = lerp(tint, base, energy) * (0.85 + 0.95 * rim);
    float alpha = clamp(0.28 + rim * 0.65 + scroll * 0.18, 0.0, 0.92);
    return float4(col, alpha);
}
