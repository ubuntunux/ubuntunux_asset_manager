#include "../common/bindless.slang"

// 5-Layer Biplanar/Stochastic anti-tiling + CDLOD vertex geomorphing + Hole Mask (`Phase 7-B`).
struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT; // tangent.w holds CDLOD morph delta
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float4 cur_clip      : TEXCOORD0;
    float4 prev_clip     : TEXCOORD1;
    float3 world_pos     : TEXCOORD2;
    float3 world_normal  : TEXCOORD3;
    float2 uv            : TEXCOORD4;
    nointerpolation uint mat_idx : TEXCOORD5;
};

float2 stochastic_hash2(float2 p) {
    return frac(sin(float2(dot(p, float2(127.1, 311.7)), dot(p, float2(269.5, 183.3)))) * 43758.5453);
}

float3 sample_stochastic_layer(uint tex_idx, float2 uv) {
    float2 cell = floor(uv);
    float2 offset = stochastic_hash2(cell);
    float3 a = sample_bindless(tex_idx, uv).rgb;
    float3 b = sample_bindless(tex_idx, uv + offset).rgb;
    float blend = smoothstep(0.2, 0.8, frac(offset.x + offset.y));
    return lerp(a, b, blend * 0.35);
}

[shader("vertex")]
VertexOutput vs_main(
    VertexInput input,
    uint instance_id : SV_InstanceID,
    uint base_instance : SV_StartInstanceLocation
) {
    InstanceDataGpu inst = g_instances[base_instance + instance_id];
    MaterialDataGpu mat = g_materials[inst.mesh_material_skin.x];
    float morph_k = clamp(mat.surface_params_0.x, 0.0, 1.0);

    float3 local_pos = input.position;
    local_pos.y += input.tangent.w * morph_k;

    float3 cur_pos = transform_cam_rel_pos(inst.camera_relative_model, local_pos);
    float3 prev_pos = transform_cam_rel_pos(inst.prev_camera_relative_model, local_pos);

    VertexOutput o;
    o.cur_clip = mul(g_frame.view_proj_cam_rel, float4(cur_pos, 1.0));
    o.prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(prev_pos, 1.0));
    o.clip_pos = o.cur_clip;
    o.world_pos = cur_pos + g_frame.camera_world_pos_time.xyz;
    o.world_normal = transform_cam_rel_dir(inst.camera_relative_model, input.normal);
    o.uv = input.uv;
    o.mat_idx = inst.mesh_material_skin.x;
    return o;
}

[shader("fragment")]
GBufferOutput fs_main(VertexOutput input) {
    MaterialDataGpu mat = g_materials[input.mat_idx];
    float hole_cutoff = mat.surface_params_0.y;
    if (hole_cutoff > 0.01) {
        float mask = sample_bindless(mat.textures_0.w, input.uv).r;
        if (mask > hole_cutoff) {
            discard;
        }
    }

    float tile_scale = max(mat.surface_params_0.z, 0.05);
    float2 tuv = input.world_pos.xz * tile_scale;
    float3 n = normalize(input.world_normal);
    float slope = saturate(1.0 - n.y);
    float height_t = saturate((input.world_pos.y + 10.0) * 0.04);

    // 5-layer blend: base(t0.x) + layer1(t1.x) + layer2(t1.y) + cliff(t1.z) + ridge(t1.w).
    float3 l0 = sample_stochastic_layer(mat.textures_0.x, tuv);
    float3 l1 = sample_stochastic_layer(mat.textures_1.x, tuv * 0.7);
    float3 l2 = sample_stochastic_layer(mat.textures_1.y, tuv * 1.3);
    float3 l3 = sample_stochastic_layer(mat.textures_1.z, input.world_pos.xy * tile_scale);
    float3 l4 = sample_stochastic_layer(mat.textures_1.w, tuv * 0.5);

    float3 low = lerp(l0, l1, smoothstep(0.15, 0.55, height_t));
    float3 mid = lerp(low, l2, smoothstep(0.45, 0.85, height_t));
    float3 cliff = lerp(mid, l3, smoothstep(0.25, 0.65, slope));
    float3 albedo = lerp(cliff, l4, smoothstep(0.75, 0.98, height_t)) * mat.base_color_factor.rgb;

    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, 0.0, lerp(0.88, 0.68, slope), mat.pbr_shading.y, n, n, SHADING_DEFAULT_LIT, vel);
}
