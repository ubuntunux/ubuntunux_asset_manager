#include "../common/bindless.slang"

// True StoneAge 5-Layer Biplanar + C1 Height-Aware Stochastic Anti-Tiling Landscape Shader.
// Layer mapping:
//   textures_0.x = sand / shoreline
//   textures_1.x = meadow grass
//   textures_1.y = cracked mud / earth trail
//   textures_1.z = stratified basalt cliff
//   textures_1.w = alpine ridge stone
//   surface_params_0.x = CDLOD morph factor
//   surface_params_0.y = hole mask cutoff (0 = disabled)
//   surface_params_0.z = world-space tile scale (default ~0.18)
//   surface_params_1.x = sea_level_y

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

static const float BIPLANAR_AXIS_CUTOFF = 0.57735;
static const float EARLY_OUT_EPS = 0.001;
static const float STOCHASTIC_NOISE_FREQ = 0.5;
static const float STOCHASTIC_INDEX_RANGE = 8.0;
static const float STOCHASTIC_HEIGHT_BIAS = 1.5;

float hash21(float2 p) {
    int2 ip = int2(floor(p));
    uint h = uint(ip.x) * 374761393u + uint(ip.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) / 16777215.0;
}

float hash21_i(int2 ip) {
    uint h = uint(ip.x) * 374761393u + uint(ip.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) / 16777215.0;
}

float2 value_noise_grad_2d(float2 p) {
    int2 i = int2(floor(p));
    float2 f = p - float2(i);
    float2 u = f * f * (3.0 - 2.0 * f);
    float2 du = 6.0 * f * (1.0 - f);
    float a = hash21_i(i);
    float b = hash21_i(i + int2(1, 0));
    float c = hash21_i(i + int2(0, 1));
    float d = hash21_i(i + int2(1, 1));
    float k0 = b - a;
    float k1 = c - a;
    float k2 = a - b - c + d;
    return du * float2(k0 + k2 * u.y, k1 + k2 * u.x);
}

float2 hash22_offset(float cell_idx, float seed) {
    float a = frac(sin(cell_idx * 127.1 + seed * 311.7) * 43758.5453);
    float b = frac(sin(cell_idx * 269.5 + seed * 183.3) * 43758.5453);
    return float2(a, b);
}

float value_noise_2d(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float4 sample_bindless_grad(uint tex_idx, float2 uv, float2 ddx_uv, float2 ddy_uv) {
    uint safe_idx = min(tex_idx, MAX_BINDLESS_TEXTURES - 1u);
    return g_textures[NonUniformResourceIndex(safe_idx)].SampleGrad(uv, ddx_uv, ddy_uv);
}

float4 sample_stochastic_grad(uint tex_idx, float2 uv, float2 ddx_uv, float2 ddy_uv, float seed) {
    float2 seed_shift = float2(seed * 17.3, seed * 31.7);
    float k = value_noise_2d(uv * STOCHASTIC_NOISE_FREQ + seed_shift) * STOCHASTIC_INDEX_RANGE;
    float idx_f = floor(k);
    float w = smoothstep(0.20, 0.80, k - idx_f);

    if (w <= EARLY_OUT_EPS) {
        return sample_bindless_grad(tex_idx, uv + hash22_offset(idx_f, seed), ddx_uv, ddy_uv);
    }
    if (w >= 1.0 - EARLY_OUT_EPS) {
        return sample_bindless_grad(tex_idx, uv + hash22_offset(idx_f + 1.0, seed), ddx_uv, ddy_uv);
    }
    float4 ca = sample_bindless_grad(tex_idx, uv + hash22_offset(idx_f, seed), ddx_uv, ddy_uv);
    float4 cb = sample_bindless_grad(tex_idx, uv + hash22_offset(idx_f + 1.0, seed), ddx_uv, ddy_uv);
    float h_bias = (cb.a - ca.a) * (w * (1.0 - w)) * STOCHASTIC_HEIGHT_BIAS;
    return lerp(ca, cb, saturate(w + h_bias));
}

float2 project_axis(float3 v, int axis) {
    if (axis == 0) return v.yz;
    if (axis == 1) return v.xz;
    return v.xy;
}

float3 sample_biplanar_layer(
    uint tex_idx,
    float2 uv_ma, float2 ddx_ma, float2 ddy_ma,
    float2 uv_me, float2 ddx_me, float2 ddy_me,
    float2 bw,
    float layer_tiling,
    float seed
) {
    float3 c_ma = sample_stochastic_grad(tex_idx, uv_ma * layer_tiling, ddx_ma * layer_tiling, ddy_ma * layer_tiling, seed).rgb;
    if (bw.y <= EARLY_OUT_EPS) {
        return c_ma;
    }
    float3 c_me = sample_stochastic_grad(tex_idx, uv_me * layer_tiling, ddx_me * layer_tiling, ddy_me * layer_tiling, seed + 101.0).rgb;
    return c_ma * bw.x + c_me * bw.y;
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
    float sea_y = mat.surface_params_1.x;
    float3 wp = input.world_pos;
    float3 n_geom = normalize(input.world_normal);
    float3 scaled_pos = wp * tile_scale;

    // Screen-space derivatives BEFORE tie-safe biplanar axis selection.
    float3 dpdx = ddx(scaled_pos);
    float3 dpdy = ddy(scaled_pos);
    float3 abs_n = abs(n_geom);
    int ma = (abs_n.x >= abs_n.y && abs_n.x >= abs_n.z) ? 0 : ((abs_n.y >= abs_n.z) ? 1 : 2);
    int mi = (abs_n.x < abs_n.y && abs_n.x < abs_n.z) ? 0 : ((abs_n.y < abs_n.z) ? 1 : 2);
    int me = 3 - ma - mi;

    float2 uv_ma = project_axis(scaled_pos, ma);
    float2 ddx_ma = project_axis(dpdx, ma);
    float2 ddy_ma = project_axis(dpdy, ma);
    float2 uv_me = project_axis(scaled_pos, me);
    float2 ddx_me = project_axis(dpdx, me);
    float2 ddy_me = project_axis(dpdy, me);

    float2 bw = float2(
        ma == 0 ? abs_n.x : (ma == 1 ? abs_n.y : abs_n.z),
        me == 0 ? abs_n.x : (me == 1 ? abs_n.y : abs_n.z)
    );
    bw = clamp((bw - BIPLANAR_AXIS_CUTOFF) / (1.0 - BIPLANAR_AXIS_CUTOFF), 0.0, 1.0);
    bw *= bw;
    bw.x = max(bw.x, 1e-5);
    bw /= (bw.x + bw.y);

    float slope = saturate(1.0 - n_geom.y);
    float h_above_sea = wp.y - sea_y;
    float bio_n = value_noise_2d(wp.xz * 0.075) * 0.65 + value_noise_2d(wp.xz * 0.21 + float2(13.4, 7.8)) * 0.35;

    float3 sand_col   = sample_biplanar_layer(mat.textures_0.x, uv_ma, ddx_ma, ddy_ma, uv_me, ddx_me, ddy_me, bw, 1.15, 11.0);
    float3 grass_col  = sample_biplanar_layer(mat.textures_1.x, uv_ma, ddx_ma, ddy_ma, uv_me, ddx_me, ddy_me, bw, 1.05, 23.0);
    float3 soil_col   = sample_biplanar_layer(mat.textures_1.y, uv_ma, ddx_ma, ddy_ma, uv_me, ddx_me, ddy_me, bw, 1.25, 37.0);
    float3 cliff_col  = sample_biplanar_layer(mat.textures_1.z, uv_ma, ddx_ma, ddy_ma, uv_me, ddx_me, ddy_me, bw, 0.85, 53.0);
    float3 ridge_col  = sample_biplanar_layer(mat.textures_1.w, uv_ma, ddx_ma, ddy_ma, uv_me, ddx_me, ddy_me, bw, 0.65, 71.0);

    // Height/slope + organic mud-trail / meadow compositing.
    float grass_w = smoothstep(0.45, 1.55, h_above_sea + (bio_n - 0.5) * 0.55);
    float soil_w = smoothstep(0.42, 0.70, bio_n) * (1.0 - smoothstep(0.08, 0.30, slope)) * smoothstep(0.60, 1.45, h_above_sea);
    float cliff_w = smoothstep(0.18, 0.52, slope);
    float ridge_w = smoothstep(7.5, 15.0, h_above_sea);

    float3 col = lerp(sand_col, grass_col, grass_w);
    col = lerp(col, soil_col, soil_w * 0.82);
    col = lerp(col, cliff_col, cliff_w);
    col = lerp(col, ridge_col, ridge_w);

    // Zero-tap world-space macro variation breaks large-scale monotony.
    float macro_low = value_noise_2d(wp.xz * 0.035);
    float macro_mid = value_noise_2d(wp.xz * 0.11 + float2(37.2, 91.8));
    float macro_tint = lerp(0.90, 1.10, macro_low * 0.65 + macro_mid * 0.35);
    float macro_rough = lerp(0.74, 0.88, macro_mid);
    float3 albedo = col * macro_tint * mat.base_color_factor.rgb;

    // Analytic C1 smoothstep gradient micro-bump (zero grid-edge impulses across integer cells).
    float luma = dot(albedo, float3(0.299, 0.587, 0.114));
    float2 ng = value_noise_grad_2d(wp.xz * 2.4) * 0.08;
    float bump_s = lerp(0.55, 0.25, cliff_w);
    float3 n_bump = normalize(n_geom + float3(-ng.x, 0.0, -ng.y) * bump_s + float3(clamp(ddx(luma), -0.15, 0.15), 0.0, clamp(ddy(luma), -0.15, 0.15)) * -0.30);

    float2 vel = compute_ndc_velocity(input.cur_clip, input.prev_clip);
    return pack_gbuffer(albedo, 0.0, lerp(macro_rough, 0.68, cliff_w), mat.pbr_shading.y, n_geom, n_bump, SHADING_DEFAULT_LIT, vel);
}
