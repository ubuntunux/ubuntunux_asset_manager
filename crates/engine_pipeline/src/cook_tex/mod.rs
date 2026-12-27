//! PBR texture physical-range auditor, ORM channel packer, and `Mip-Tail-First`
//! `BC7` / `BC5` / `BC4` / `BC3` / `BC1` / `RGBA8` DDS cooker (`Phase 1-B`, `ADR-010`).

use core_schema::{
    Diagnostic, OrmPackSpec, PbrAuditReport, TextureCookFormat, TextureCookReport, TextureUsage,
};
use image::imageops::FilterType;
use image::{ImageBuffer, Rgba, RgbaImage};
use rusty_dds::{Dds, DecodeContent, DxgiFormat, EncodeLayout};
use std::fs;
use std::path::Path;
use thiserror::Error;

const MIP_TAIL_MAX_DIM: u32 = 64;

#[derive(Debug, Error)]
pub enum TextureCookError {
    #[error("IO error at '{path}': {detail}")]
    Io { path: String, detail: String },
    #[error("image decode error at '{path}': {detail}")]
    ImageDecode { path: String, detail: String },
    #[error("JSON parse error at '{path}': {detail}")]
    Json { path: String, detail: String },
    #[error("DDS encode failed for '{path}': {detail}")]
    DdsEncode { path: String, detail: String },
}

/// Computes the full 2D mip chain count matching Vulkan/DirectX conventions.
pub fn calc_mip_levels(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (u32::BITS - max_dim.leading_zeros()).max(1)
}

fn mip_chain_bytes(width: u32, height: u32, mips: u32, block_bytes: Option<u64>) -> u64 {
    let mut total = 0u64;
    let mut w = width.max(1);
    let mut h = height.max(1);
    for _ in 0..mips {
        let level = if let Some(bpb) = block_bytes {
            (w as u64).div_ceil(4) * (h as u64).div_ceil(4) * bpb
        } else {
            u64::from(w) * u64::from(h) * 4
        };
        total = total.saturating_add(level);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    total
}

fn format_block_bytes(fmt: TextureCookFormat) -> Option<u64> {
    match fmt {
        TextureCookFormat::Bc1 | TextureCookFormat::Bc4 => Some(8),
        TextureCookFormat::Bc3 | TextureCookFormat::Bc5 | TextureCookFormat::Bc7 => Some(16),
        TextureCookFormat::Rgba8 | TextureCookFormat::Auto => None,
    }
}

fn resolve_format(
    requested: TextureCookFormat,
    usage: TextureUsage,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> TextureCookFormat {
    let bcn_ok = width >= 4 && height >= 4 && width.is_multiple_of(4) && height.is_multiple_of(4);
    if !bcn_ok {
        return TextureCookFormat::Rgba8;
    }
    match requested {
        TextureCookFormat::Auto => match usage {
            TextureUsage::Albedo | TextureUsage::Orm | TextureUsage::Ui => TextureCookFormat::Bc7,
            TextureUsage::Normal => TextureCookFormat::Bc5,
            TextureUsage::Mask => {
                let opaque = rgba.chunks_exact(4).all(|px| px[3] == 255);
                if opaque {
                    TextureCookFormat::Bc4
                } else {
                    TextureCookFormat::Bc7
                }
            }
        },
        explicit => explicit,
    }
}

fn to_dds_content_and_dxgi(fmt: TextureCookFormat, srgb: bool) -> (DecodeContent, DxgiFormat) {
    match fmt {
        TextureCookFormat::Bc1 => (
            DecodeContent::Bc1,
            if srgb {
                DxgiFormat::BC1_UNorm_sRGB
            } else {
                DxgiFormat::BC1_UNorm
            },
        ),
        TextureCookFormat::Bc3 => (
            DecodeContent::Bc3,
            if srgb {
                DxgiFormat::BC3_UNorm_sRGB
            } else {
                DxgiFormat::BC3_UNorm
            },
        ),
        TextureCookFormat::Bc4 => (DecodeContent::Bc4UNorm, DxgiFormat::BC4_UNorm),
        TextureCookFormat::Bc5 => (DecodeContent::Bc5UNorm, DxgiFormat::BC5_UNorm),
        TextureCookFormat::Bc7 => (
            DecodeContent::Bc7,
            if srgb {
                DxgiFormat::BC7_UNorm_sRGB
            } else {
                DxgiFormat::BC7_UNorm
            },
        ),
        TextureCookFormat::Rgba8 | TextureCookFormat::Auto => (
            DecodeContent::Rgba8,
            if srgb {
                DxgiFormat::R8G8B8A8_UNorm_sRGB
            } else {
                DxgiFormat::R8G8B8A8_UNorm
            },
        ),
    }
}

/// Audits physical PBR ranges on an RGBA8 image (albedo sRGB `[30..243]`, normal unit length & `+Z`).
pub fn audit_pbr_rgba8(
    rgba: &[u8],
    width: u32,
    height: u32,
    usage: TextureUsage,
    source_label: &str,
) -> PbrAuditReport {
    let pixel_count = (width as usize * height as usize).max(1);
    let mut min_luma = 1.0_f32;
    let mut max_luma = 0.0_f32;
    let mut luma_sum = 0.0_f64;
    let mut dark_outliers = 0usize;
    let mut bright_outliers = 0usize;
    let mut invalid_normals = 0usize;
    let mut inverted_z = 0usize;

    for px in rgba.chunks_exact(4) {
        let r = f32::from(px[0]) / 255.0;
        let g = f32::from(px[1]) / 255.0;
        let b = f32::from(px[2]) / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
        luma_sum += f64::from(luma);

        if usage == TextureUsage::Albedo {
            if px[0] < 30 && px[1] < 30 && px[2] < 30 {
                dark_outliers += 1;
            }
            if px[0] > 243 && px[1] > 243 && px[2] > 243 {
                bright_outliers += 1;
            }
        } else if usage == TextureUsage::Normal {
            let nx = r * 2.0 - 1.0;
            let ny = g * 2.0 - 1.0;
            let nz = b * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if !(0.85..=1.15).contains(&len) {
                invalid_normals += 1;
            }
            if px[2] < 128 {
                inverted_z += 1;
            }
        }
    }

    let dark_ratio = dark_outliers as f32 / pixel_count as f32;
    let bright_ratio = bright_outliers as f32 / pixel_count as f32;
    let invalid_normal_ratio = invalid_normals as f32 / pixel_count as f32;
    let inverted_z_ratio = inverted_z as f32 / pixel_count as f32;
    let mut diagnostics = Vec::new();

    if usage == TextureUsage::Albedo && dark_ratio > 0.05 {
        diagnostics.push(Diagnostic::warning(
            "PBR_ALBEDO_TOO_DARK",
            source_label,
            format!(
                "{:.1}% of albedo pixels are below sRGB 30 (crushed black)",
                dark_ratio * 100.0
            ),
            "Raise dark dielectric albedo values into sRGB 30..243.",
        ));
    }
    if usage == TextureUsage::Albedo && bright_ratio > 0.05 {
        diagnostics.push(Diagnostic::warning(
            "PBR_ALBEDO_TOO_BRIGHT",
            source_label,
            format!(
                "{:.1}% of albedo pixels exceed sRGB 243 (snow/energy blowout)",
                bright_ratio * 100.0
            ),
            "Clamp bright albedo values below sRGB 243.",
        ));
    }
    if usage == TextureUsage::Normal && invalid_normal_ratio > 0.05 {
        diagnostics.push(Diagnostic::warning(
            "PBR_NORMAL_UNNORMALIZED",
            source_label,
            format!(
                "{:.1}% of normal texels deviate from unit length [0.85..1.15]",
                invalid_normal_ratio * 100.0
            ),
            "Renormalize tangent-space normal vectors before cooking.",
        ));
    }
    if usage == TextureUsage::Normal && inverted_z_ratio > 0.01 {
        diagnostics.push(Diagnostic::warning(
            "PBR_NORMAL_INVERTED_Z",
            source_label,
            format!(
                "{:.1}% of normal texels have negative Z (B < 128)",
                inverted_z_ratio * 100.0
            ),
            "Ensure tangent-space normals face +Z.",
        ));
    }

    PbrAuditReport {
        usage,
        width,
        height,
        min_luma: if rgba.is_empty() { 0.0 } else { min_luma },
        max_luma,
        mean_luma: (luma_sum / pixel_count as f64) as f32,
        dark_outlier_ratio: dark_ratio,
        bright_outlier_ratio: bright_ratio,
        invalid_normal_ratio,
        inverted_z_ratio,
        diagnostics,
    }
}

fn encode_dds_bytes(
    rgba: &[u8],
    width: u32,
    height: u32,
    fmt: TextureCookFormat,
    srgb: bool,
    mip_levels: u32,
    label: &str,
) -> Result<Vec<u8>, TextureCookError> {
    let (content, target_dxgi) = to_dds_content_and_dxgi(fmt, srgb);
    let layout = EncodeLayout::flat_2d(content, width, height).with_mips(mip_levels);
    let mut dds =
        Dds::encode_from_rgba8(rgba, layout).map_err(|err| TextureCookError::DdsEncode {
            path: label.to_owned(),
            detail: format!("{err:?}"),
        })?;
    if let Some(ref mut h10) = dds.header10 {
        h10.dxgi_format = target_dxgi;
    }
    let mut out = Vec::with_capacity(148 + dds.data.len());
    dds.write(&mut out)
        .map_err(|err| TextureCookError::DdsEncode {
            path: label.to_owned(),
            detail: format!("{err:?}"),
        })?;
    Ok(out)
}

fn mip_tail_path_for(out_dds: &Path) -> std::path::PathBuf {
    let stem = out_dds
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("texture");
    out_dds.with_file_name(format!("{stem}.tail.dds"))
}

/// Cooks an RGBA8 image into a full mip-chain `.dds` and an embedded-ready `<= 64×64` `.tail.dds`.
#[allow(clippy::too_many_arguments)]
pub fn cook_rgba8_to_dds(
    rgba: &[u8],
    width: u32,
    height: u32,
    usage: TextureUsage,
    requested_format: TextureCookFormat,
    srgb: bool,
    source_label: &str,
    out_dds: &Path,
) -> Result<TextureCookReport, TextureCookError> {
    let effective_format = resolve_format(requested_format, usage, width, height, rgba);
    let mip_levels = calc_mip_levels(width, height);
    let audit = audit_pbr_rgba8(rgba, width, height, usage, source_label);

    let full_bytes = encode_dds_bytes(
        rgba,
        width,
        height,
        effective_format,
        srgb,
        mip_levels,
        source_label,
    )?;

    // Determine Mip-Tail-First embedded slice (`max(w, h) <= 64`).
    let mut tail_level = 0u32;
    let mut tw = width.max(1);
    let mut th = height.max(1);
    while (tw > MIP_TAIL_MAX_DIM || th > MIP_TAIL_MAX_DIM) && tail_level + 1 < mip_levels {
        tw = (tw / 2).max(1);
        th = (th / 2).max(1);
        tail_level += 1;
    }

    let tail_rgba: Vec<u8> =
        if tw == width && th == height {
            rgba.to_vec()
        } else {
            let src_img: RgbaImage = ImageBuffer::from_raw(width, height, rgba.to_vec())
                .ok_or_else(|| TextureCookError::ImageDecode {
                    path: source_label.to_owned(),
                    detail: "RGBA buffer size mismatch".to_owned(),
                })?;
            image::imageops::resize(&src_img, tw, th, FilterType::Triangle).into_raw()
        };
    let tail_fmt = resolve_format(effective_format, usage, tw, th, &tail_rgba);
    let tail_mips = calc_mip_levels(tw, th);
    let tail_bytes = encode_dds_bytes(&tail_rgba, tw, th, tail_fmt, srgb, tail_mips, source_label)?;

    if let Some(parent) = out_dds.parent() {
        fs::create_dir_all(parent).map_err(|err| TextureCookError::Io {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }
    fs::write(out_dds, &full_bytes).map_err(|err| TextureCookError::Io {
        path: out_dds.display().to_string(),
        detail: err.to_string(),
    })?;
    let tail_path = mip_tail_path_for(out_dds);
    fs::write(&tail_path, &tail_bytes).map_err(|err| TextureCookError::Io {
        path: tail_path.display().to_string(),
        detail: err.to_string(),
    })?;

    let vram_before_bytes = mip_chain_bytes(width, height, mip_levels, None);
    let vram_after_bytes = mip_chain_bytes(
        width,
        height,
        mip_levels,
        format_block_bytes(effective_format),
    );
    let vram_savings_ratio = if vram_before_bytes > 0 {
        1.0 - (vram_after_bytes as f32 / vram_before_bytes as f32)
    } else {
        0.0
    };

    Ok(TextureCookReport {
        source_path: source_label.to_owned(),
        out_dds_path: out_dds.display().to_string(),
        mip_tail_dds_path: tail_path.display().to_string(),
        usage,
        requested_format,
        effective_format,
        srgb,
        width,
        height,
        mip_levels,
        mip_tail_first_level: tail_level,
        mip_tail_width: tw,
        mip_tail_height: th,
        mip_tail_bytes: tail_bytes.len() as u64,
        vram_before_bytes,
        vram_after_bytes,
        vram_savings_ratio,
        audit,
    })
}

/// Loads a PNG image from disk and cooks it to DDS + `.tail.dds`.
pub fn cook_png_file(
    source_png: &Path,
    out_dds: &Path,
    usage: TextureUsage,
    format: TextureCookFormat,
    srgb: bool,
) -> Result<TextureCookReport, TextureCookError> {
    let img = image::open(source_png)
        .map_err(|err| TextureCookError::ImageDecode {
            path: source_png.display().to_string(),
            detail: err.to_string(),
        })?
        .to_rgba8();
    let (w, h) = img.dimensions();
    cook_rgba8_to_dds(
        &img.into_raw(),
        w,
        h,
        usage,
        format,
        srgb,
        &source_png.display().to_string(),
        out_dds,
    )
}

/// Reads an [`OrmPackSpec`] JSON file, packs AO/Roughness/Metallic channels into RGBA8, and cooks to DDS.
pub fn cook_orm_pack_file(
    pack_json_path: &Path,
    out_dds: &Path,
    format: TextureCookFormat,
) -> Result<TextureCookReport, TextureCookError> {
    let raw = fs::read_to_string(pack_json_path).map_err(|err| TextureCookError::Io {
        path: pack_json_path.display().to_string(),
        detail: err.to_string(),
    })?;
    let spec: OrmPackSpec = serde_json::from_str(&raw).map_err(|err| TextureCookError::Json {
        path: pack_json_path.display().to_string(),
        detail: err.to_string(),
    })?;
    let base_dir = pack_json_path.parent().unwrap_or_else(|| Path::new("."));
    let load_opt = |rel: &Option<String>| -> Result<Option<RgbaImage>, TextureCookError> {
        let Some(p) = rel else {
            return Ok(None);
        };
        let full = base_dir.join(p);
        let img = image::open(&full)
            .map_err(|err| TextureCookError::ImageDecode {
                path: full.display().to_string(),
                detail: err.to_string(),
            })?
            .to_rgba8();
        Ok(Some(img))
    };

    let ao_img = load_opt(&spec.ao_path)?;
    let r_img = load_opt(&spec.roughness_path)?;
    let m_img = load_opt(&spec.metallic_path)?;

    let mut w = 64u32;
    let mut h = 64u32;
    for img in [&ao_img, &r_img, &m_img].into_iter().flatten() {
        w = w.max(img.width());
        h = h.max(img.height());
    }
    let def_ao = spec.default_ao.unwrap_or(255);
    let def_r = spec.default_roughness.unwrap_or(128);
    let def_m = spec.default_metallic.unwrap_or(0);

    let fit = |opt: Option<RgbaImage>| -> Option<RgbaImage> {
        opt.map(|im| {
            if im.width() == w && im.height() == h {
                im
            } else {
                image::imageops::resize(&im, w, h, FilterType::Triangle)
            }
        })
    };
    let ao_img = fit(ao_img);
    let r_img = fit(r_img);
    let m_img = fit(m_img);

    let mut packed = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let ao = ao_img
                .as_ref()
                .map(|i| i.get_pixel(x, y)[0])
                .unwrap_or(def_ao);
            let ro = r_img
                .as_ref()
                .map(|i| i.get_pixel(x, y)[0])
                .unwrap_or(def_r);
            let me = m_img
                .as_ref()
                .map(|i| i.get_pixel(x, y)[0])
                .unwrap_or(def_m);
            packed.put_pixel(x, y, Rgba([ao, ro, me, 255]));
        }
    }

    cook_rgba8_to_dds(
        &packed.into_raw(),
        w,
        h,
        TextureUsage::Orm,
        format,
        false,
        &pack_json_path.display().to_string(),
        out_dds,
    )
}

#[cfg(test)]
mod tests;
