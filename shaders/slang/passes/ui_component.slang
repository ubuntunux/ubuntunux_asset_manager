// Shared Componentized UI Shader (`StoneAge` Parity).
// Supports:
//   - Solid & textured quads
//   - 3-slice / 9-slice axis remapping (`map_nine_slice_axis`)
//   - Rounded rectangle SDF with anti-aliased border stroke
//   - Parent clip rectangle masking (`clip_rect`)
//   - Perceptual alpha ramp for R8_UNORM font atlases (`gamma=0.90`, `contrast=0.45`)

struct UiPushConstants {
    float4x4 ortho_view_proj; // 64B
    float4 clip_rect;         // 16B: xy=min_px, zw=max_px (zw <= xy disables clip)
    float4 widget_rect;       // 16B: xy=pos_px, zw=size_px
    float4 slice_border;      // 16B: left, right, top, bottom in px (0 = stretched)
    float4 style_params;      // 16B: x=corner_radius_px, y=border_width_px, z=mode(0=solid,1=tex,2=font,3=9slice), w=aa_px
};

[[vk::push_constant]]
UiPushConstants g_ui;

[[vk::binding(0, 0)]]
Sampler2D g_ui_tex;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float2 uv       : TEXCOORD0;
    [[vk::location(2)]] float4 color    : COLOR0;
};

struct VertexOutput {
    float4 clip_pos : SV_Position;
    float2 screen_p : TEXCOORD0;
    float2 uv       : TEXCOORD1;
    float4 color    : COLOR0;
};

float map_nine_slice_axis(float local_t, float dst_len, float src_border_min, float src_border_max, float tex_len) {
    float b0 = min(src_border_min, dst_len * 0.49);
    float b1 = min(src_border_max, dst_len * 0.49);
    float p = local_t * dst_len;
    float u0 = src_border_min / max(tex_len, 1.0);
    float u1 = 1.0 - (src_border_max / max(tex_len, 1.0));
    if (p < b0) {
        return (p / max(b0, 1e-4)) * u0;
    }
    if (p > dst_len - b1) {
        return u1 + ((p - (dst_len - b1)) / max(b1, 1e-4)) * (1.0 - u1);
    }
    return u0 + ((p - b0) / max(dst_len - b0 - b1, 1e-4)) * (u1 - u0);
}

float sd_rounded_box(float2 p, float2 half_ext, float r) {
    float rad = min(r, min(half_ext.x, half_ext.y));
    float2 q = abs(p) - half_ext + float2(rad, rad);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - rad;
}

float font_perceptual_alpha(float a) {
    float g = pow(clamp(a, 0.0, 1.0), 0.90);
    float c = clamp((g - 0.5) * (1.0 + 0.45) + 0.5, 0.0, 1.0);
    return c;
}

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput out_v;
    out_v.clip_pos = mul(g_ui.ortho_view_proj, float4(input.position, 1.0));
    out_v.screen_p = input.position.xy;
    out_v.uv = input.uv;
    out_v.color = input.color;
    return out_v;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target0 {
    if (g_ui.clip_rect.z > g_ui.clip_rect.x && g_ui.clip_rect.w > g_ui.clip_rect.y) {
        if (input.screen_p.x < g_ui.clip_rect.x || input.screen_p.x > g_ui.clip_rect.z
            || input.screen_p.y < g_ui.clip_rect.y || input.screen_p.y > g_ui.clip_rect.w) {
            discard;
        }
    }

    int mode = int(g_ui.style_params.z + 0.5);
    float4 col = input.color;

    if (mode == 1) {
        col *= g_ui_tex.Sample(input.uv);
    } else if (mode == 2) {
        float cov = font_perceptual_alpha(g_ui_tex.Sample(input.uv).r);
        col.a *= cov;
    } else if (mode == 3) {
        uint tw, th;
        g_ui_tex.GetDimensions(tw, th);
        float2 local_t = clamp((input.screen_p - g_ui.widget_rect.xy) / max(g_ui.widget_rect.zw, 1.0), 0.0, 1.0);
        float su = map_nine_slice_axis(local_t.x, g_ui.widget_rect.z, g_ui.slice_border.x, g_ui.slice_border.y, float(tw));
        float sv = map_nine_slice_axis(local_t.y, g_ui.widget_rect.w, g_ui.slice_border.z, g_ui.slice_border.w, float(th));
        col *= g_ui_tex.Sample(float2(su, sv));
    }

    float radius = g_ui.style_params.x;
    float border_w = g_ui.style_params.y;
    if ((radius > 0.01 || border_w > 0.01) && g_ui.widget_rect.z > 0.5 && g_ui.widget_rect.w > 0.5) {
        float2 half_ext = g_ui.widget_rect.zw * 0.5;
        float2 center = g_ui.widget_rect.xy + half_ext;
        float d = sd_rounded_box(input.screen_p - center, half_ext, radius);
        float aa = max(g_ui.style_params.w, 1.0);
        float fill_a = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d);
        if (border_w > 0.01) {
            float border_a = smoothstep(-border_w - aa * 0.5, -border_w + aa * 0.5, d);
            col.rgb = lerp(col.rgb, min(col.rgb * 1.45 + 0.08, 1.0), border_a * 0.65);
        }
        col.a *= fill_a;
    }

    if (col.a <= 0.004) {
        discard;
    }
    return col;
}
