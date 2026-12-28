#pragma once

// Global Set 0 Bindless + MaterialData SSBO + 4-MRT G-Buffer contract (`Phase 7-B`, `ADR-002` / `ADR-008`).
// Zero `mat3` fields; every struct matches Rust `rhi_vk::bindless` byte-for-byte.

static const float GB_PI = 3.14159265359;
static const uint MAX_BINDLESS_TEXTURES = 1024u;

static const uint SHADING_DEFAULT_LIT = 0u;
static const uint SHADING_SUBSURFACE_FACE = 1u;
static const uint SHADING_FOLIAGE = 2u;
static const uint SHADING_STYLIZED_TOON = 3u;
static const uint SHADING_UNLIT = 4u;

// 272 bytes (16B aligned).
struct GlobalFrameUniform {
    float4x4 view_proj_cam_rel;      // 64
    float4x4 prev_view_proj_cam_rel; // 64
    float4x4 view_cam_rel;           // 64
    float4 sun_dir_intensity;        // 16: xyz=dir toward sun, w=intensity
    float4 camera_world_pos_time;    // 16: xyz=world cam pos, w=elapsed time sec
    float4 jitter_curr_prev;         // 16: xy=curr ndc jitter, zw=prev ndc jitter
    float4 wind_dir_strength;        // 16: xz=wind dir, y=gust freq, w=strength
    float4 screen_size_inv;          // 16: xy=internal size, zw=1/internal size
};

// 176 bytes (16B aligned).
struct InstanceDataGpu {
    float4x4 camera_relative_model;      // 64
    float4x4 prev_camera_relative_model; // 64
    float4 bounds_center_radius;         // 16: xyz=cam-rel center, w=sphere radius
    uint4 mesh_material_skin;            // 16: x=material_idx, y=skin_offset, z=flags, w=lod_dither_bits
    uint4 draw_cmd_template;             // 16: x=index_count, y=first_index, z=vertex_offset_bits, w=entity_id
};

// 128 bytes (SSBO — extensible beyond 128B PushConstant limit).
struct MaterialDataGpu {
    float4 base_color_factor;         // 16
    float4 emissive_factor_intensity; // 16: rgb=color, w=intensity
    float4 pbr_shading;               // 16: x=roughness, y=metallic, z=ao, w=shading_model_id
    uint4 textures_0;                 // 16: x=albedo, y=normal, z=orm, w=mask_or_detail
    uint4 textures_1;                 // 16: x=layer1, y=layer2, z=layer3, w=layer4
    float4 surface_params_0;          // 16: archetype-specific params
    float4 surface_params_1;          // 16: archetype-specific params
    float4 extra_params;              // 16: reserved additive-only slot
};

// 16 bytes <= 128B.
struct GBufferPushConstants {
    uint archetype_flags;
    uint frame_index;
    float dither_override;
    float pad;
};

[[vk::push_constant]]
GBufferPushConstants g_gb_pc;

[[vk::binding(0, 0)]] ConstantBuffer<GlobalFrameUniform> g_frame;
[[vk::binding(1, 0)]] StructuredBuffer<InstanceDataGpu> g_instances;
[[vk::binding(2, 0)]] StructuredBuffer<MaterialDataGpu> g_materials;
[[vk::binding(3, 0)]] StructuredBuffer<float4x4> g_curr_bones;
[[vk::binding(4, 0)]] StructuredBuffer<float4x4> g_prev_bones;
[[vk::binding(5, 0)]] Sampler2D g_textures[1024];

struct GBufferOutput {
    float4 rt0_albedo_emissive : SV_Target0; // rgb=albedo, a=compressed emissive
    float4 rt1_material_vnorm  : SV_Target1; // r=roughness, g=metallic, ba=oct vertex normal [0..1]
    float4 rt2_normal_shading  : SV_Target2; // rgb=world normal [0..1], a=shading_model_id / 255
    float2 rt3_velocity        : SV_Target3; // RG16F screen-space velocity (curr_uv - prev_uv)
};

float2 oct_wrap(float2 v) {
    return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

float2 octahedral_encode_dir(float3 n) {
    float3 d = normalize(n);
    d /= max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    float2 p = d.xy;
    if (d.z < 0.0) {
        p = oct_wrap(p);
    }
    return p * 0.5 + 0.5;
}

float3 transform_cam_rel_pos(float4x4 model, float3 local_pos) {
    return mul(model, float4(local_pos, 1.0)).xyz;
}

float3 transform_cam_rel_dir(float4x4 model, float3 local_dir) {
    float3x3 upper = float3x3(model[0].xyz, model[1].xyz, model[2].xyz);
    return normalize(mul(upper, local_dir));
}

float2 compute_ndc_velocity(float4 cur_clip, float4 prev_clip) {
    float2 cur_ndc = cur_clip.xy / max(cur_clip.w, 1e-5);
    float2 prev_ndc = prev_clip.xy / max(prev_clip.w, 1e-5);
    cur_ndc -= g_frame.jitter_curr_prev.xy;
    prev_ndc -= g_frame.jitter_curr_prev.zw;
    return (cur_ndc - prev_ndc) * 0.5;
}

float stbn_hash(float2 pixel_pos, uint frame_idx) {
    float t = float(frame_idx & 63u) * 0.61803398875;
    float h = sin(dot(pixel_pos, float2(12.9898, 78.233)) + t * 43.123) * 43758.5453;
    return frac(h);
}

void stbn_dither_discard(float2 pixel_pos, float alpha, uint frame_idx) {
    if (alpha < 0.999) {
        float threshold = stbn_hash(pixel_pos, frame_idx);
        if (alpha < threshold) {
            discard;
        }
    }
}

float4 sample_bindless(uint tex_idx, float2 uv) {
    uint safe_idx = min(tex_idx, MAX_BINDLESS_TEXTURES - 1u);
    return g_textures[NonUniformResourceIndex(safe_idx)].Sample(uv);
}

GBufferOutput pack_gbuffer(
    float3 albedo,
    float emissive_strength,
    float roughness,
    float metallic,
    float3 vertex_normal,
    float3 world_normal,
    uint shading_model_id,
    float2 velocity
) {
    GBufferOutput out_g;
    float em_comp = clamp(emissive_strength / (1.0 + emissive_strength), 0.0, 1.0);
    out_g.rt0_albedo_emissive = float4(clamp(albedo, 0.0, 1.0), em_comp);
    out_g.rt1_material_vnorm = float4(
        clamp(roughness, 0.04, 1.0),
        clamp(metallic, 0.0, 1.0),
        octahedral_encode_dir(vertex_normal)
    );
    out_g.rt2_normal_shading = float4(
        normalize(world_normal) * 0.5 + 0.5,
        float(shading_model_id) / 255.0
    );
    out_g.rt3_velocity = velocity;
    return out_g;
}
