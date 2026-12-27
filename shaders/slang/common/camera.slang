#pragma once

// Shared camera uniform matching CPU `core_math::perspective_lh_reverse_z_vk`
// and `Camera-Relative Rendering` (`ADR-008`).
struct CameraUniform {
    float4x4 view_proj_cam_rel;
    float4x4 view_cam_rel;
    float4 sun_dir_intensity;   // xyz: normalized direction toward sun, w: intensity
    float4 camera_world_pos_pad;
};

static const float PI = 3.14159265359;

float3 transform_camera_relative_position(float4x4 cam_rel_model, float3 local_pos) {
    return mul(cam_rel_model, float4(local_pos, 1.0)).xyz;
}

float3 transform_world_normal(float4x4 cam_rel_model, float3 local_normal) {
    float3x3 upper = float3x3(
        cam_rel_model[0].xyz,
        cam_rel_model[1].xyz,
        cam_rel_model[2].xyz
    );
    return normalize(mul(upper, local_normal));
}

float distribution_ggx(float n_dot_h, float roughness) {
    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = (n_dot_h * n_dot_h * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float n_dot_x, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-6);
}

float3 fresnel_schlick(float cos_theta, float3 f0) {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float3 aces_filmic_tonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float3 eval_simple_pbr_lighting(
    float3 base_color,
    float3 world_normal,
    float3 view_dir,
    float3 sun_dir,
    float sun_intensity,
    float roughness,
    float metallic,
    float ambient_strength
) {
    float3 n = normalize(world_normal);
    float3 v = normalize(view_dir);
    float3 l = normalize(sun_dir);
    float3 h = normalize(v + l);

    float n_dot_l = max(dot(n, l), 0.0);
    float n_dot_v = max(dot(n, v), 1e-4);
    float n_dot_h = max(dot(n, h), 0.0);
    float v_dot_h = max(dot(v, h), 0.0);

    float r = clamp(roughness, 0.05, 1.0);
    float m = clamp(metallic, 0.0, 1.0);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), base_color, m);

    float ndf = distribution_ggx(n_dot_h, r);
    float geo = geometry_schlick_ggx(n_dot_v, r) * geometry_schlick_ggx(n_dot_l, r);
    float3 fres = fresnel_schlick(v_dot_h, f0);

    float3 specular = (ndf * geo * fres) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    float3 kd = (1.0 - fres) * (1.0 - m);
    float3 diffuse = kd * base_color / PI;

    float3 sun_color = float3(1.0, 0.96, 0.89) * (sun_intensity * 3.1);
    float3 direct = (diffuse + specular) * sun_color * n_dot_l;

    // Hemisphere ambient (warm ground bounce + cool sky fill) + subtle rim light.
    float hemi = n.y * 0.5 + 0.5;
    float3 sky_fill = float3(0.28, 0.34, 0.46);
    float3 ground_bounce = float3(0.16, 0.13, 0.10);
    float3 hemi_irradiance = lerp(ground_bounce, sky_fill, hemi) * ambient_strength;
    float3 ambient = base_color * (1.0 - m * 0.55) * hemi_irradiance;

    float rim = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.0) * 0.18 * (1.0 - r * 0.5);
    float3 rim_light = lerp(float3(0.35, 0.42, 0.55), f0 + 0.25, m) * rim;

    return aces_filmic_tonemap(direct + ambient + rim_light);
}
