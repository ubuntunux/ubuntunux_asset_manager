#include "../common/bindless.slang"

// True StoneAge 4-Cascade Mipmapped FFT Infinite Projected Ocean Shader.
// Renders AFTER `atmo_clouds_composite` so `g_scene_color_opaque` contains the lit opaque seabed
// plus full Bruneton sky + 32-step volumetric clouds + opaque Froxel fog for crisp refraction & SSR.
// Outputs MRT: SV_Target0 = Linear HDR (RGBA16F), SV_Target1 = Wave Motion Vectors (RG16F).

struct OceanUniform {
    float4x4 inv_view_proj_cam_rel; // 64
    float4 prev_cam_delta_and_sea;  // 16: xyz = cam_pos - prev_cam_pos, w = sea_level_y
    float4 cascade_sizes;           // 16: [5488.0, 392.0, 28.0, 2.0]
    float4 sun_color_and_coverage;  // 16: rgb = sun_color, w = cloud_coverage
    float4 moon_dir_and_intensity;  // 16: xyz = moon_dir, w = moon_intensity
    float4 ocean_params_0;          // 16: x = amplitude, y = wind_01, z = rain_intensity, w = far_dist
    float4 ocean_params_1;          // 16: x = cell_x, y = cell_y, z = eclipse_totality, w = froxel_far_m
    uint4 ocean_flags;              // 16: x = caustics, y = ssr, z = froxel, w = frame_index
    float4 fog_tint_start;          // 16: rgb = fog_tint, w = fog_start_m
    float4 near_far_and_pad;        // 16: x = near_m, y = far_m, z = fog_density, w = froxel_near_m
};

struct ShadowUniform {
    float4x4 csm_vp[4];      // 256
    float4 csm_splits;       // 16
    float4 csm_texel_sizes;  // 16
    float4 dpsm_lights[8];   // 128
    uint4 shadow_flags;      // 16: x=csm_count, y=enable_pcss, z=dpsm_count, w=enable_contact
};

[[vk::binding(0, 1)]] Sampler2DArray g_ocean_disp_foam;
[[vk::binding(1, 1)]] Sampler2D g_scene_color_opaque;
[[vk::binding(2, 1)]] Sampler2D g_scene_depth_rev_z;
[[vk::binding(3, 1)]] Sampler2DArray g_ocean_normal_var;
[[vk::binding(4, 1)]] SamplerCube g_ibl_prefilter;
[[vk::binding(5, 1)]] ConstantBuffer<OceanUniform> u_ocean;
[[vk::binding(6, 1)]] ConstantBuffer<ShadowUniform> u_shd;
[[vk::binding(7, 1)]] Sampler2DArray g_csm_shadow;
[[vk::binding(8, 1)]] Sampler3D g_froxel_integrated;
[[vk::binding(9, 1)]] SamplerCube g_ibl_irradiance;

static const float OCEAN_PI = 3.14159265359;
static const float OCEAN_ATTEN_MAX_DEPTH = 20.0;
static const float OCEAN_DEEP_WATER_DEPTH = 100.0;

struct VertexInput {
    [[vk::location(0)]] float2 in_ndc : POSITION;
};

struct VertexOutput {
    float4 clip_pos      : SV_Position;
    float4 uvs_and_wave  : TEXCOORD0; // xy = world xz, z = wave_disp_y, w = length(wave_disp.xz)
    float4 rel_and_fade  : TEXCOORD1; // xyz = pos_cr, w = screen_fade
    float4 nrm_and_noise : TEXCOORD2; // xyz = vertex_normal, w = macro noise
    float3 prev_clip_xyw : TEXCOORD3; // prev_clip.xyw
    float crest_foam     : TEXCOORD4;
};

struct OceanFragOut {
    float4 color    : SV_Target0;
    float2 velocity : SV_Target1;
};

float hash21(float2 p) {
    p = frac(p * float2(127.1, 311.7));
    p += dot(p, p + 34.23);
    return frac(p.x * p.y);
}

float2 hash22(float2 p) {
    float3 p3 = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.xx + p3.yz) * p3.zy);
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

float ign_noise(float2 px) {
    return frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
}

float2 vogel_disk(int i, int n, float phi) {
    float r = sqrt((float(i) + 0.5) / float(n));
    float theta = float(i) * 2.3999632 + phi;
    return float2(cos(theta), sin(theta)) * r;
}

float3 reconstruct_cam_rel(float2 uv, float depth_rev_z) {
    float4 clip = float4(uv * 2.0 - 1.0, depth_rev_z, 1.0);
    float4 wp = mul(u_ocean.inv_view_proj_cam_rel, clip);
    return wp.xyz / max(abs(wp.w), 1e-6);
}

float3 unproject_ray(float2 ndc_xy) {
    float4 p_near = mul(u_ocean.inv_view_proj_cam_rel, float4(ndc_xy, 0.9, 1.0));
    float4 p_far  = mul(u_ocean.inv_view_proj_cam_rel, float4(ndc_xy, 0.01, 1.0));
    float3 rn = p_near.xyz / max(abs(p_near.w), 1e-6);
    float3 rf = p_far.xyz / max(abs(p_far.w), 1e-6);
    return normalize(rf - rn);
}

float3 project_ray_to_ocean(
    float3 ray_dir,
    float2 cam_fwd_xz,
    float3 cam_pos,
    float sea_y,
    float far_dist,
    out float out_dist
) {
    float height_diff = sea_y - cam_pos.y;
    float dist = far_dist;
    float2 horiz = cam_fwd_xz;
    float rxz2 = dot(ray_dir.xz, ray_dir.xz);
    if (rxz2 > 1e-8) {
        float2 cand = ray_dir.xz * rsqrt(rxz2);
        horiz = (dot(cand, cam_fwd_xz) >= 0.05) ? cand : cam_fwd_xz;
    }

    if (height_diff < 0.0) {
        if (ray_dir.y < -1e-5) {
            float t = height_diff / ray_dir.y;
            if (t > 0.0 && t < far_dist) {
                dist = t;
                out_dist = dist;
                return float3(cam_pos.x + dist * ray_dir.x, sea_y, cam_pos.z + dist * ray_dir.z);
            }
        }
    } else {
        if (ray_dir.y > 1e-5) {
            float t = height_diff / ray_dir.y;
            if (t > 0.0 && t < far_dist) {
                dist = t;
                out_dist = dist;
                return float3(cam_pos.x + dist * ray_dir.x, sea_y, cam_pos.z + dist * ray_dir.z);
            }
        }
    }
    out_dist = far_dist;
    return float3(cam_pos.x + far_dist * horiz.x, sea_y, cam_pos.z + far_dist * horiz.y);
}

float sample_vs_water_depth(float2 suv, float sea_y, float cam_y) {
    float2 c_uv = clamp(suv, float2(0.001, 0.001), float2(0.999, 0.999));
    float d = g_scene_depth_rev_z.SampleLevel(c_uv, 0.0).r;
    if (d <= 1e-5) {
        return OCEAN_ATTEN_MAX_DEPTH;
    }
    float3 scene_cr = reconstruct_cam_rel(c_uv, d);
    return max(0.0, sea_y - (scene_cr.y + cam_y));
}

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    float3 cam_pos = g_frame.camera_world_pos_time.xyz;
    float sea_y = u_ocean.prev_cam_delta_and_sea.w;
    float height_diff = sea_y - cam_pos.y;
    bool is_under_water = height_diff > 0.0;
    float far_dist = clamp(u_ocean.ocean_params_0.w, 200.0, 80000.0);
    float amplitude = max(u_ocean.ocean_params_0.x, 0.0);

    float3 cam_fwd = g_frame.view_cam_rel[2].xyz;
    float2 cam_fwd_xz = (dot(cam_fwd.xz, cam_fwd.xz) > 1e-6) ? normalize(cam_fwd.xz) : float2(0.0, 1.0);

    float2 scaled_ndc = input.in_ndc * 1.06;
    float3 ray_dir = unproject_ray(scaled_ndc);
    float ray_dist = far_dist;
    float3 world_pos = project_ray_to_ocean(ray_dir, cam_fwd_xz, cam_pos, sea_y, far_dist, ray_dist);
    float3 rel_pos = world_pos - cam_pos;
    float2 u = world_pos.xz;

    float3 wave_disp = float3(0.0, 0.0, 0.0);
    float3 vertex_normal = float3(0.0, 1.0, 0.0);
    float vertex_noise = 0.5;
    float crest_foam = 0.0;

    float horizon_fade = smoothstep(far_dist * 0.98, far_dist * 0.85, ray_dist);
    if (horizon_fade > 0.0) {
        float dx_dist = far_dist;
        float dy_dist = far_dist;
        float2 cell_sz = u_ocean.ocean_params_1.xy;
        float2 ux = project_ray_to_ocean(unproject_ray(scaled_ndc + float2(cell_sz.x * 1.5, 0.0)), cam_fwd_xz, cam_pos, sea_y, far_dist, dx_dist).xz;
        float2 uy = project_ray_to_ocean(unproject_ray(scaled_ndc + float2(0.0, cell_sz.y * 1.5)), cam_fwd_xz, cam_pos, sea_y, far_dist, dy_dist).xz;
        float2 dux = abs(ux - u) * 2.0;
        float2 duy = abs(uy - u) * 2.0;

        float vertex_water_depth = OCEAN_ATTEN_MAX_DEPTH;
        if (!is_under_water) {
            float4 base_clip = mul(g_frame.view_proj_cam_rel, float4(rel_pos, 1.0));
            if (base_clip.w > 0.001) {
                float2 base_uv = (base_clip.xy / base_clip.w) * 0.5 + 0.5;
                float d_c = sample_vs_water_depth(base_uv, sea_y, cam_pos.y);
                float2 tap = cell_sz * 0.75;
                float d_l = sample_vs_water_depth(base_uv + float2(-tap.x, 0.0), sea_y, cam_pos.y);
                float d_r = sample_vs_water_depth(base_uv + float2( tap.x, 0.0), sea_y, cam_pos.y);
                float d_u = sample_vs_water_depth(base_uv + float2(0.0, -tap.y), sea_y, cam_pos.y);
                float d_d = sample_vs_water_depth(base_uv + float2(0.0,  tap.y), sea_y, cam_pos.y);
                float d_min = min(d_c, min(min(d_l, d_r), min(d_u, d_d)));
                vertex_water_depth = lerp(d_c, d_min, 0.65);
            }
        }

        float4 wave_atten = float4(
            smoothstep(3.0, 18.0, vertex_water_depth),
            smoothstep(1.2, 8.0, vertex_water_depth),
            smoothstep(0.25, 3.0, vertex_water_depth),
            smoothstep(0.05, 1.2, vertex_water_depth)
        );
        float choppy_atten = smoothstep(0.4, 4.0, vertex_water_depth);

        float cell_footprint = max(length(dux), length(duy));
        float log2_fp = log2(max(cell_footprint * 256.0, 1.0));
        float4 L = max(u_ocean.cascade_sizes, float4(0.5, 0.5, 0.5, 0.5));
        float4 lods = clamp(float4(log2_fp) - log2(L), 0.0, 5.0);

        float3 dP = float3(0.0, 0.0, 0.0);
        float4 s0 = g_ocean_disp_foam.SampleLevel(float3(u / L.x, 0.0), lods.x);
        float4 s1 = g_ocean_disp_foam.SampleLevel(float3(u / L.y, 1.0), lods.y);
        float4 s2 = g_ocean_disp_foam.SampleLevel(float3(u / L.z, 2.0), lods.z);
        float4 s3 = (lods.w < 5.0) ? g_ocean_disp_foam.SampleLevel(float3(u / L.w, 3.0), lods.w) : float4(0.0, 0.0, 0.0, 0.0);

        dP.y  = s0.y * wave_atten.x + s1.y * wave_atten.y + s2.y * wave_atten.z + s3.y * wave_atten.w;
        dP.xz = (s0.xz * wave_atten.x + s1.xz * wave_atten.y + s2.xz * wave_atten.z + s3.xz * wave_atten.w) * choppy_atten;
        crest_foam = max(max(s0.w * wave_atten.x, s1.w * wave_atten.y), max(s2.w * wave_atten.z, s3.w * wave_atten.w));

        wave_disp = dP * (amplitude * horizon_fade);
        if (!is_under_water && vertex_water_depth < OCEAN_ATTEN_MAX_DEPTH) {
            float max_h = vertex_water_depth * 0.28;
            wave_disp.y = clamp(wave_disp.y, -max_h, max_h);
        }

        float3 raw_n = float3(-dP.x, dP.y * 0.5 + 0.5, -dP.z);
        vertex_normal = normalize(lerp(
            float3(0.0, 1.0, 0.0),
            normalize(raw_n),
            saturate(amplitude) * smoothstep(0.0, 1.5, vertex_water_depth) * horizon_fade
        ));

        world_pos += wave_disp;
        rel_pos = world_pos - cam_pos;
        vertex_noise = value_noise_2d(world_pos.xz * 0.045) * 0.65 + value_noise_2d(world_pos.xz * 0.11 + float2(7.3, 19.1)) * 0.35;
    }

    float4 clip_pos = mul(g_frame.view_proj_cam_rel, float4(rel_pos, 1.0));
    float4 prev_clip = mul(g_frame.prev_view_proj_cam_rel, float4(rel_pos + u_ocean.prev_cam_delta_and_sea.xyz, 1.0));

    float screen_fade = 1.0;

    VertexOutput o;
    o.clip_pos = clip_pos;
    o.uvs_and_wave = float4(u, wave_disp.y, length(wave_disp.xz));
    o.rel_and_fade = float4(rel_pos, screen_fade);
    o.nrm_and_noise = float4(vertex_normal, vertex_noise);
    o.prev_clip_xyw = float3(prev_clip.xy, prev_clip.w);
    o.crest_foam = crest_foam;
    return o;
}

float3 fresnel_schlick(float cos_t, float3 f0) {
    float x = clamp(1.0 - cos_t, 0.0, 1.0);
    float x2 = x * x;
    return f0 + (1.0 - f0) * (x2 * x2 * x);
}

float ggx_specular(float3 F, float ndl, float ndv, float ndh, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(OCEAN_PI * d * d, 1e-5);
    float k = ((rough + 1.0) * (rough + 1.0)) / 8.0;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    return (D * G * F.x) / max(4.0 * ndv * ndl, 1e-4);
}

// Crisp cellular Voronoi web matching StoneAge shoreline swash foam and sunlit caustics.
float voronoi_ridge(float2 p, float phase) {
    float2 n = floor(p);
    float2 f = frac(p);
    float f1 = 8.0;
    float f2 = 8.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 rnd = hash22(n + g);
            float2 o = 0.5 + 0.42 * sin(phase + 6.2831853 * rnd);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    return sqrt(f2) - sqrt(f1);
}

float eval_foam_web(float2 p, float phase) {
    float edge = voronoi_ridge(p, phase);
    return smoothstep(0.24, 0.02, edge);
}

float eval_caustic_cell(float2 p, float phase) {
    float edge = voronoi_ridge(p, phase);
    return pow(clamp(1.0 - smoothstep(0.0, 0.30, edge), 0.0, 1.0), 2.4);
}

float sample_csm_water_layer(int cascade, float3 pos_cr, float2 px) {
    float4 sc = mul(u_shd.csm_vp[cascade], float4(pos_cr + float3(0.0, 0.04, 0.0), 1.0));
    if (abs(sc.w) < 1e-5) return 1.0;
    float3 ndc = sc.xyz / sc.w;
    float2 suv = ndc.xy * 0.5 + 0.5;
    if (suv.x < 0.002 || suv.x > 0.998 || suv.y < 0.002 || suv.y > 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    float receiver_z = ndc.z - (0.00030 + float(cascade) * 0.00018);
    float phi = ign_noise(px) * 6.2831853;
    float rad = 1.6 / 2048.0;
    float vis = 0.0;
    for (int i = 0; i < 8; ++i) {
        float2 off = vogel_disk(i, 8, phi) * rad;
        float d = g_csm_shadow.SampleLevel(float3(suv + off, float(cascade)), 0.0).r;
        vis += (receiver_z <= d) ? 1.0 : 0.0;
    }
    return vis * 0.125;
}

float eval_water_csm_shadow(float3 pos_cr, float view_dist, float2 px) {
    uint cnt = u_shd.shadow_flags.x;
    if (cnt == 0u) return 1.0;
    int c = 0;
    for (int i = 0; i < 3; ++i) {
        if (uint(i + 1) < cnt && view_dist > u_shd.csm_splits[i]) {
            c = i + 1;
        }
    }
    float s = sample_csm_water_layer(c, pos_cr, px);
    if (uint(c + 1) < cnt) {
        float split_far = u_shd.csm_splits[c];
        float blend_start = split_far * 0.85;
        if (view_dist > blend_start) {
            float s2 = sample_csm_water_layer(c + 1, pos_cr, px);
            float t = clamp((view_dist - blend_start) / max(split_far - blend_start, 0.1), 0.0, 1.0);
            s = lerp(s, s2, t);
        }
    }
    return s;
}

[shader("fragment")]
OceanFragOut fs_main(VertexOutput input) {
    OceanFragOut out_f;
    float2 screen_uv = input.clip_pos.xy * g_frame.screen_size_inv.zw;
    float2 clamped_uv = clamp(screen_uv, float2(0.001, 0.001), float2(0.999, 0.999));

    if (input.prev_clip_xyw.z > 1e-5) {
        float2 curr_ndc = screen_uv * 2.0 - 1.0;
        float2 prev_ndc = input.prev_clip_xyw.xy / input.prev_clip_xyw.z;
        out_f.velocity = (curr_ndc - prev_ndc) * 0.5 - (g_frame.jitter_curr_prev.xy - g_frame.jitter_curr_prev.zw);
    } else {
        out_f.velocity = float2(0.0, 0.0);
    }

    float3 cam_pos = g_frame.camera_world_pos_time.xyz;
    float time_s = g_frame.camera_world_pos_time.w;
    float sea_y = u_ocean.prev_cam_delta_and_sea.w;
    bool is_under_water = cam_pos.y < sea_y;
    float far_dist = clamp(u_ocean.ocean_params_0.w, 200.0, 80000.0);
    float wind_01 = clamp(u_ocean.ocean_params_0.y, 0.0, 1.0);
    float rain_int = clamp(u_ocean.ocean_params_0.z, 0.0, 1.0);
    float cloud_cov = clamp(u_ocean.sun_color_and_coverage.w, 0.0, 1.0);
    float eclipse_dim = lerp(1.0, 0.08, clamp(u_ocean.ocean_params_1.z, 0.0, 1.0));
    float screen_fade = smoothstep(0.95, 1.0, saturate(input.rel_and_fade.w));

    float3 rel_pos = input.rel_and_fade.xyz;
    float3 world_pos = rel_pos + cam_pos;
    float dist = length(rel_pos);
    float3 eye_vec = (dist > 1e-4) ? (rel_pos / dist) : float3(0.0, -1.0, 0.0);
    float3 vertex_normal = normalize(input.nrm_and_noise.xyz);
    float vertex_noise = input.nrm_and_noise.w;
    float2 u = input.uvs_and_wave.xy;

    // Exact 3D opaque seabed/rock reconstruction from Reversed-Z scene depth.
    float dev_d = g_scene_depth_rev_z.SampleLevel(clamped_uv, 0.0).r;
    bool has_scene_depth = dev_d > 1e-5;
    float3 scene_rel = has_scene_depth
        ? reconstruct_cam_rel(clamped_uv, dev_d)
        : (eye_vec * (dist + OCEAN_DEEP_WATER_DEPTH));
    float scene_dist = has_scene_depth ? length(scene_rel) : (dist + OCEAN_DEEP_WATER_DEPTH);
    float ray_depth_unrefracted = has_scene_depth ? max(0.0, scene_dist - dist) : OCEAN_DEEP_WATER_DEPTH;
    float vertical_depth_unrefracted = has_scene_depth
        ? max(0.0, world_pos.y - (scene_rel.y + cam_pos.y))
        : OCEAN_DEEP_WATER_DEPTH;

    if (!is_under_water && has_scene_depth && ray_depth_unrefracted < 0.004) {
        discard;
    }

    // 4-cascade FFT slopes + exact mip-filtered Ross sub-pixel slope variance.
    float frag_atten_d = is_under_water ? OCEAN_ATTEN_MAX_DEPTH : min(vertical_depth_unrefracted, OCEAN_ATTEN_MAX_DEPTH);
    float4 slope_atten = float4(
        smoothstep(3.0, 18.0, frag_atten_d),
        smoothstep(1.2, 8.0, frag_atten_d),
        smoothstep(0.25, 3.0, frag_atten_d),
        lerp(0.20, 1.0, smoothstep(0.02, 0.75, frag_atten_d))
    );
    float4 L_sz = max(u_ocean.cascade_sizes, float4(0.5, 0.5, 0.5, 0.5));
    float4 nv0 = g_ocean_normal_var.Sample(float3(u / L_sz.x, 0.0));
    float4 nv1 = g_ocean_normal_var.Sample(float3(u / L_sz.y, 1.0));
    float4 nv2 = g_ocean_normal_var.Sample(float3(u / L_sz.z, 2.0));
    float2 slopes = nv0.xy * slope_atten.x + nv1.xy * slope_atten.y + nv2.xy * slope_atten.z;
    float subpixel_var =
        max((nv0.z - nv0.x * nv0.x) + (nv0.w - nv0.y * nv0.y), 0.0) * (slope_atten.x * slope_atten.x)
        + max((nv1.z - nv1.x * nv1.x) + (nv1.w - nv1.y * nv1.y), 0.0) * (slope_atten.y * slope_atten.y)
        + max((nv2.z - nv2.x * nv2.x) + (nv2.w - nv2.y * nv2.y), 0.0) * (slope_atten.z * slope_atten.z);
    if (dist < 90.0) {
        float4 nv3 = g_ocean_normal_var.Sample(float3(u / L_sz.w, 3.0));
        slopes += nv3.xy * slope_atten.w;
        subpixel_var += max((nv3.z - nv3.x * nv3.x) + (nv3.w - nv3.y * nv3.y), 0.0) * (slope_atten.w * slope_atten.w);
    }

    // 2-layer physical world-XZ raindrop ripples (0.70m and 1.15m cells).
    float ripple_foam = 0.0;
    if (!is_under_water && rain_int > 0.01 && dist < 55.0) {
        float rain_w = rain_int * smoothstep(55.0, 10.0, dist);
        float2 r_slopes = float2(0.0, 0.0);
        float cells[2] = { 0.70, 1.15 };
        float speeds[2] = { 1.35, 0.95 };
        float2 offs[2] = { float2(0.0, 0.0), float2(17.3, 31.7) };
        for (int li = 0; li < 2; ++li) {
            float2 rp = u / cells[li] + offs[li];
            float2 cell = floor(rp);
            float2 f = frac(rp);
            float h1 = frac(sin(dot(cell, float2(127.1, 311.7))) * 43758.5453);
            float h2 = frac(sin(dot(cell, float2(269.5, 183.3))) * 43758.5453);
            float h3 = frac(sin(dot(cell, float2(419.2, 371.9))) * 43758.5453);
            float2 dc = lerp(float2(0.2, 0.2), float2(0.8, 0.8), float2(h1, h2));
            float t = frac(time_s * speeds[li] + h3);
            float ring_r = t * 0.42;
            float2 delta = f - dc;
            float d_r = length(delta);
            if (d_r > 1e-4) {
                float dr = d_r - ring_r;
                float sigma = lerp(0.035, 0.065, t);
                float env = exp(-(dr * dr) / (2.0 * sigma * sigma));
                float fade = smoothstep(0.0, 0.08, t) * pow(1.0 - t, 1.4);
                float ph = dr * 48.0;
                r_slopes += (delta / d_r) * (-sin(ph) * env * fade * 0.24);
                ripple_foam = max(ripple_foam, pow(saturate(cos(ph) * 0.5 + 0.5), 3.0) * env * fade);
            }
        }
        slopes += r_slopes * rain_w;
        ripple_foam *= 0.18 * rain_w;
    }

    float3 V_raw = -eye_vec;
    float3 V = is_under_water ? float3(V_raw.x, abs(V_raw.y), V_raw.z) : V_raw;
    float3 N = normalize(float3(-slopes.x, 1.0, -slopes.y) + vertex_normal * 0.15);
    float3 smooth_N = normalize(float3(-slopes.x * 0.62, 1.0, -slopes.y * 0.62) + vertex_normal * 0.25);

    float3 L = normalize(g_frame.sun_dir_intensity.xyz);
    float3 H = normalize(V + L);
    float NoL = dot(N, L);
    float clamped_NoL = clamp(NoL, 0.0, 1.0);
    float NoV = clamp(dot(N, V), 0.001, 1.0);
    float NoH = clamp(dot(N, H), 0.001, 1.0);
    float VoH = clamp(dot(H, V), 0.001, 1.0);
    float3 smoothR = reflect(-V, smooth_N);
    smoothR = normalize(float3(smoothR.x, max(smoothR.y, 0.02), smoothR.z));

    // Depth-validated Snell refraction fetch against `g_scene_color_opaque`.
    static const float REFRACT_CUTOFF_DIST = 26.0;
    bool needs_refract = is_under_water || (has_scene_depth && ray_depth_unrefracted < REFRACT_CUTOFF_DIST);
    float2 final_refr_uv = clamped_uv;
    float optical_depth = ray_depth_unrefracted;
    float vertical_depth = vertical_depth_unrefracted;
    float3 ground_pos = scene_rel + cam_pos;

    if (needs_refract) {
        float r_str = is_under_water
            ? (0.025 / (1.0 + dist * 0.03))
            : (0.022 * smoothstep(0.05, 1.2, ray_depth_unrefracted) / (1.0 + dist * 0.035));
        float2 refr_uv = clamp(clamped_uv + N.xz * r_str, float2(0.001, 0.001), float2(0.999, 0.999));
        float refr_d = g_scene_depth_rev_z.SampleLevel(refr_uv, 0.0).r;
        bool has_rd = refr_d > 1e-5;
        float3 refr_scene_rel = has_rd
            ? reconstruct_cam_rel(refr_uv, refr_d)
            : (eye_vec * (dist + OCEAN_DEEP_WATER_DEPTH));
        float refr_dist = has_rd ? length(refr_scene_rel) : (dist + OCEAN_DEEP_WATER_DEPTH);
        if (has_rd && refr_dist > dist) {
            final_refr_uv = refr_uv;
            optical_depth = max(0.0, refr_dist - dist);
            vertical_depth = max(0.0, world_pos.y - (refr_scene_rel.y + cam_pos.y));
            ground_pos = refr_scene_rel + cam_pos;
        }
    }

    // Per-pixel CSM shadow reception on water.
    float sun_horizon_fade = smoothstep(0.0, 0.06, L.y);
    float shadow_factor = (L.y > 0.0) ? eval_water_csm_shadow(rel_pos, dist, input.clip_pos.xy) * sun_horizon_fade : 0.0;

    float3 sky_irr = g_ibl_irradiance.SampleLevel(float3(0.0, 1.0, 0.0), 0.0).rgb;
    float cloud_dim = lerp(1.0, 0.55, smoothstep(0.55, 1.0, cloud_cov));
    float3 eff_sky_irr = sky_irr * cloud_dim * lerp(1.0, 0.52, rain_int) * eclipse_dim;
    float3 direct_sun = u_ocean.sun_color_and_coverage.rgb * g_frame.sun_dir_intensity.w * shadow_factor * eclipse_dim;

    // Multi-band Pacific turquoise-to-cobalt volume scatter color.
    float3 shallow_scatter = float3(0.0080, 0.0520, 0.1150);
    float3 deep_scatter = float3(0.0025, 0.0200, 0.0640);
    float3 mid_scatter = lerp(shallow_scatter, deep_scatter, 0.55);
    float3 abyss_scatter = deep_scatter * 0.72;
    float color_d = is_under_water ? dist : vertical_depth;
    float3 volume_col = lerp(shallow_scatter, mid_scatter, saturate(1.0 - exp(-color_d * 0.65)));
    volume_col = lerp(volume_col, deep_scatter, saturate(1.0 - exp(-max(0.0, color_d - 1.2) * 0.42)));
    volume_col = lerp(volume_col, abyss_scatter, saturate(1.0 - exp(-max(0.0, color_d - 4.0) * 0.25)));
    volume_col = lerp(volume_col, abyss_scatter, saturate(1.0 - exp(-dist * 0.010)) * 0.40);

    // Physical two-way Beer-Lambert spectral absorption + refracted seabed + chromatic Voronoi caustics.
    float3 transmittance = float3(0.0, 0.0, 0.0);
    float3 raw_under = float3(0.0, 0.0, 0.0);
    float3 under_col = float3(0.0, 0.0, 0.0);
    if (needs_refract) {
        float3 sigma = float3(0.50, 0.26, 0.11);
        float abs_d = is_under_water ? dist : (optical_depth + vertical_depth * 0.45);
        float cutoff_fade = is_under_water ? 1.0 : smoothstep(REFRACT_CUTOFF_DIST, REFRACT_CUTOFF_DIST - 8.0, optical_depth);
        transmittance = exp(-sigma * abs_d) * cutoff_fade;
        if (is_under_water && !has_scene_depth) {
            raw_under = g_ibl_prefilter.SampleLevel(normalize(eye_vec + float3(N.x, 0.0, N.z) * 0.15), 0.0).rgb;
        } else {
            raw_under = g_scene_color_opaque.SampleLevel(final_refr_uv, 0.0).rgb;
        }
        under_col = raw_under;

        if (u_ocean.ocean_flags.x > 0u && !is_under_water && has_scene_depth) {
            float c_fade = smoothstep(0.02, 0.24, vertical_depth) * exp(-max(0.0, vertical_depth - 0.6) * 0.36);
            if (c_fade > 0.001 && shadow_factor > 0.001) {
                float2 c_proj = ground_pos.xz - L.xz * (vertical_depth / max(L.y, 0.25));
                float2 c_warp = float2(
                    value_noise_2d(c_proj * 0.42 + float2(time_s * 0.18, -time_s * 0.14)),
                    value_noise_2d(c_proj * 0.42 + float2(-time_s * 0.13, time_s * 0.16) + float2(9.1, 4.7))
                ) * 0.45 - 0.225;
                float2 c_uv_a = c_proj * 0.85 + c_warp + N.xz * 0.20;
                float2 c_uv_b = c_proj * 1.38 - c_warp * 0.75 - N.xz * 0.15 + float2(3.7, 7.1);
                float ph_a = time_s * 1.05;
                float ph_b = time_s * 0.82 + 2.1;
                static const float CHROMA = 0.018;
                float3 caust;
                caust.r = eval_caustic_cell(c_uv_a + float2(0.0, CHROMA), ph_a);
                caust.g = eval_caustic_cell(c_uv_a + float2(CHROMA, 0.0), ph_a);
                caust.b = eval_caustic_cell(c_uv_a - float2(CHROMA, CHROMA), ph_a);
                float cb = eval_caustic_cell(c_uv_b, ph_b);
                caust += float3(cb, cb, cb) * 0.42;
                float3 sun_caust = min(u_ocean.sun_color_and_coverage.rgb * g_frame.sun_dir_intensity.w * 0.25, float3(1.2, 1.2, 1.2));
                under_col += (under_col * 0.52 + sun_caust * 0.14) * caust * (c_fade * shadow_factor * screen_fade);
            }
        }
    }

    // Animated Voronoi cellular shoreline swash foam + whitecaps.
    float foam_amount = 0.0;
    float3 foam_albedo = float3(0.84, 0.89, 0.94);
    if (!is_under_water) {
        float swash_phase = time_s * 0.95 + vertex_noise * 5.0 + sin(u.x * 0.08 + u.y * 0.07) * 1.2;
        float swash = sin(swash_phase);
        float swash_sub = sin(swash_phase * 0.61 + 1.8);
        float swash_reach = swash * 0.5 + 0.5;

        float shore_opacity = 0.0;
        float shore_t = 1.0;
        if (vertical_depth < 1.05) {
            float shore_w = lerp(0.45, 0.85, vertex_noise) * lerp(0.75, 1.30, swash_reach);
            shore_t = saturate((vertical_depth - 0.01) / max(shore_w - 0.01, 0.05));
            float land_fade = smoothstep(0.005, 0.070, vertical_depth);
            float inv_s = 1.0 - smoothstep(0.0, 1.0, shore_t);
            shore_opacity = land_fade * inv_s * sqrt(max(inv_s, 0.0)) * lerp(0.72, 1.0, swash_reach);
        }

        float crest_h = smoothstep(0.28, 0.55, input.uvs_and_wave.z);
        float crest_sharp = smoothstep(0.22, 0.58, length(slopes) + input.uvs_and_wave.w * 0.45);
        float white_cap = saturate(max(input.crest_foam * 0.22, crest_h * crest_sharp) * (0.25 + 0.45 * wind_01) * smoothstep(0.8, 3.0, vertical_depth) * 0.45);

        if (max(max(shore_opacity, white_cap), ripple_foam) > 0.001) {
            float2 distort = float2(
                value_noise_2d(u * 0.55 + float2(time_s * 0.14, -time_s * 0.11)),
                value_noise_2d(u * 0.55 + float2(-time_s * 0.10, time_s * 0.13) + float2(11.3, 5.7))
            ) * 0.24 - 0.12;
            float2 sw1 = float2(swash * 0.14 + swash_sub * 0.05, -swash * 0.11 + swash_sub * 0.06);
            float2 sw2 = float2(-swash * 0.09 + swash_sub * 0.08, swash * 0.10 + swash_sub * 0.05);
            float f_cells = eval_foam_web(u * 1.15 + sw1 + distort + N.xz * 0.08, time_s * 0.55);
            float f_macro = eval_foam_web(u * 0.52 + sw2 + distort * 0.65, time_s * 0.38 + 1.4);
            float foam_pat = f_cells * 0.76 + f_macro * 0.24;

            float shore_cut = lerp(0.24, 0.72, shore_t);
            float shore_alpha = smoothstep(shore_cut - 0.08, shore_cut + 0.12, foam_pat) * shore_opacity * 0.78;
            float crest_alpha = smoothstep(lerp(0.80, 0.42, white_cap) - 0.08, lerp(0.80, 0.42, white_cap) + 0.08, foam_pat) * smoothstep(0.0, 0.40, white_cap) * 0.38;
            float rip_alpha = ripple_foam * 0.4;
            foam_amount = saturate(max(max(shore_alpha, crest_alpha), rip_alpha));
        }
    }

    // Exact Ross slope-variance filtered roughness & physical water Fresnel (F0 = 0.02).
    float3 F0 = float3(0.02, 0.02, 0.02);
    float fresnel = fresnel_schlick(clamp(dot(smooth_N, V), 0.0, 1.0), F0).x;
    float water_rough = clamp(sqrt(0.04 * 0.04 + subpixel_var * 0.35) + saturate(dist / 400.0) * 0.08, 0.035, 0.32);
    float surf_rough = lerp(water_rough, 0.75, foam_amount);

    // 28-step IGN-jittered Screen-Space Reflection (SSR) on water over `g_scene_color_opaque`.
    float3 ibl_refl = g_ibl_prefilter.SampleLevel(smoothR, surf_rough * 5.0).rgb * lerp(1.0, 0.55, rain_int) * eclipse_dim;
    float3 env_refl = ibl_refl;
    if (u_ocean.ocean_flags.y > 0u && !is_under_water && foam_amount < 0.85 && dist < 140.0) {
        float jitter = ign_noise(input.clip_pos.xy) - 0.5;
        float3 ray_orig = rel_pos + float3(0.0, 0.06, 0.0);
        float max_ray = min(38.0, 14.0 + dist * 0.45);
        static const int SSR_STEPS = 28;
        for (int s = 1; s <= SSR_STEPS; ++s) {
            float frac_s = (float(s) + jitter * 0.65) / float(SSR_STEPS);
            float t = frac_s * frac_s * max_ray + 0.14;
            float3 rp = ray_orig + smoothR * t;
            float4 clip = mul(g_frame.view_proj_cam_rel, float4(rp, 1.0));
            if (clip.w <= 1e-4) break;
            float3 ndc = clip.xyz / clip.w;
            float2 suv = ndc.xy * 0.5 + 0.5;
            if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) break;

            float sd = g_scene_depth_rev_z.SampleLevel(suv, 0.0).r;
            if (sd <= 1e-5) continue;
            if (sd > ndc.z) {
                float3 hit_rel = reconstruct_cam_rel(suv, sd);
                float hit_wy = hit_rel.y + cam_pos.y;
                float thick = max(0.35, t * 0.12);
                if (hit_wy >= world_pos.y - 0.15 && length(hit_rel - rp) < thick + 1.2) {
                    float2 ndc_h = suv * 2.0 - 1.0;
                    float2 edge_v = clamp((abs(ndc_h) - 0.75) / 0.25, 0.0, 1.0);
                    float edge_f = saturate(1.0 - length(edge_v));
                    float dist_f = smoothstep(140.0, 90.0, dist);
                    float ray_f = smoothstep(0.0, 0.06, smoothR.y);
                    float ssr_w = edge_f * dist_f * ray_f * (1.0 - foam_amount);
                    float3 hit_col = max(g_scene_color_opaque.SampleLevel(suv, 0.0).rgb, float3(0.0, 0.0, 0.0));
                    env_refl = lerp(ibl_refl, hit_col, ssr_w);
                    break;
                }
            }
        }
    }

    // Direct sun GGX glint + moonlight + wave-crest turquoise SSS + internal wrap scatter.
    float3 F_sun = fresnel_schlick(VoH, F0);
    float3 sun_spec = ggx_specular(F_sun, max(clamped_NoL, 1e-4), NoV, NoH, surf_rough) * clamped_NoL * direct_sun;
    float3 diff_light = direct_sun * (clamped_NoL * 0.78 + 0.12) + eff_sky_irr * (0.5 + 0.5 * vertex_normal.y);

    float night_f = smoothstep(0.15, -0.1, L.y);
    if (night_f > 0.001) {
        float3 m_dir = normalize(u_ocean.moon_dir_and_intensity.xyz);
        float m_nol = max(0.0, dot(N, m_dir));
        float3 m_h = normalize(V + m_dir);
        float3 m_f = fresnel_schlick(clamp(dot(m_h, V), 0.001, 1.0), F0);
        float3 m_col = float3(0.45, 0.58, 0.85) * u_ocean.moon_dir_and_intensity.w * night_f;
        diff_light += (m_nol * 0.5 + 0.15) * m_col;
        sun_spec += ggx_specular(m_f, max(m_nol, 1e-4), NoV, clamp(dot(N, m_h), 0.001, 1.0), surf_rough) * m_nol * m_col * 0.6;
    }

    float sss_back = pow(saturate(dot(V, -L + N * 0.50)), 3.0);
    float sss_side = pow(1.0 - NoV, 2.0) * (0.45 + 0.55 * saturate(NoL * 0.5 + 0.5));
    float sss_crest = saturate(input.uvs_and_wave.z * 1.8 + 0.32) * smoothstep(0.6, 3.5, vertical_depth);
    float3 sss_rad = direct_sun * float3(0.012, 0.115, 0.20) * ((sss_back * 1.35 + sss_side * 0.55) * sss_crest) * 0.55;
    float3 internal_scat = (direct_sun * (0.28 + 0.22 * saturate(NoL * 0.5 + 0.5)) + eff_sky_irr * 0.35) * volume_col;

    float3 water_body = diff_light * volume_col + internal_scat + sss_rad;
    float3 refr_and_vol = under_col * transmittance + water_body * (float3(1.0, 1.0, 1.0) - transmittance);
    float shallow_refl_fade = is_under_water ? 1.0 : smoothstep(0.0, 0.22, ray_depth_unrefracted);
    float3 water_surf = refr_and_vol * (1.0 - fresnel * shallow_refl_fade) + (env_refl * fresnel + sun_spec) * shallow_refl_fade;

    // 0..14cm water-ground contact dissolve + crisp shoreline cellular foam.
    float water_edge = (is_under_water ? 1.0 : smoothstep(0.0, 0.14, ray_depth_unrefracted)) * screen_fade;
    float3 blended = water_surf;
    if (water_edge < 0.999) {
        float3 unrefr_scene = (needs_refract && !is_under_water && ray_depth_unrefracted < 0.15)
            ? raw_under
            : g_scene_color_opaque.SampleLevel(clamped_uv, 0.0).rgb;
        blended = lerp(unrefr_scene, water_surf, water_edge);
    }

    float3 foam_lit = foam_albedo * (direct_sun * saturate(NoL * 0.5 + 0.5) + eff_sky_irr * 0.68);
    float foam_edge = (is_under_water ? 0.0 : smoothstep(0.005, 0.070, ray_depth_unrefracted)) * screen_fade;
    float3 col = lerp(blended, foam_lit, foam_amount * foam_edge);

    // Froxel volumetric fog & horizon aerial perspective melt into sky dome.
    if (u_ocean.ocean_flags.z > 0u) {
        float fn = max(u_ocean.near_far_and_pad.w, 0.1);
        float ff = max(u_ocean.ocean_params_1.w, fn + 1.0);
        float fz = clamp(log(max(dist, fn) / fn) / log(ff / fn), 0.0, 1.0);
        float4 fog = g_froxel_integrated.SampleLevel(float3(clamped_uv, fz), 0.0);
        col = col * fog.a + fog.rgb;
    }

    float3 hor_dir = normalize(float3(eye_vec.x, 0.04, eye_vec.z));
    float3 hor_sky = g_ibl_prefilter.SampleLevel(hor_dir, 1.0).rgb * eclipse_dim;
    float fog_start = max(u_ocean.fog_tint_start.w, 0.0);
    float fog_ap = 1.0 - exp(-max(dist - fog_start, 0.0) * max(u_ocean.near_far_and_pad.z, 0.001));
    float hor_melt = smoothstep(far_dist * 0.55, far_dist * 0.98, dist);
    col = lerp(col, hor_sky, saturate(max(fog_ap * 0.42, hor_melt)));

    out_f.color = float4(clamp(col, float3(0.0, 0.0, 0.0), float3(32.0, 32.0, 32.0)), 1.0);
    return out_f;
}
