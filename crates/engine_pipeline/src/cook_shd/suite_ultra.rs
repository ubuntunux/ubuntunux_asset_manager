//! `StoneAge Ultra` parity shader compiler suite (`engine_pipeline::cook_shd`).
//! Compiles and `spirq`-reflects every additional Slang/GLSL shader consumed by
//! `FullGraphicsRuntime` (`Ultra` mode: 6 G-Buffer archetypes, CSM/DPSM shadows,
//! 2-Pass Hi-Z, 3D Clustered Lighting, Multi-Mip Split-Sum IBL, 2D Stockham IFFT Ocean,
//! Multi-Scattering Atmosphere, 3D Cloud Noise, CSM-Shadowed Froxel Fog, Temporal SSR/SSGI,
//! and Live 1.0x AOV Inspector).

use crate::cook_shd::ShaderCookError;
use crate::cook_shd::ShaderStage;
use crate::cook_shd::compiler::{CompiledShader, compile_glsl, compile_slang};
use std::path::Path;

pub struct UltraRendererExtras {
    pub gbuffer_skinned_vs: CompiledShader,
    pub gbuffer_skinned_fs: CompiledShader,
    pub gbuffer_face_vs: CompiledShader,
    pub gbuffer_face_fs: CompiledShader,
    pub gbuffer_foliage_vs: CompiledShader,
    pub gbuffer_foliage_fs: CompiledShader,
    pub gbuffer_landscape_vs: CompiledShader,
    pub gbuffer_landscape_fs: CompiledShader,
    pub gbuffer_triplanar_vs: CompiledShader,
    pub gbuffer_triplanar_fs: CompiledShader,
    pub water_surface_ultra_vs: CompiledShader,
    pub water_surface_ultra_fs: CompiledShader,
    pub ocean_projected_vs: CompiledShader,
    pub ocean_projected_fs: CompiledShader,
    pub shadow_depth_vs: CompiledShader,
    pub shadow_depth_fs: CompiledShader,
    pub shadow_depth_skinned_vs: CompiledShader,
    pub shadow_depth_skinned_fs: CompiledShader,
    pub hiz_cull_ultra_cs: CompiledShader,
    pub brdf_lut_cs: CompiledShader,
    pub sky_cubemap_gen_cs: CompiledShader,
    pub cluster_cull_cs: CompiledShader,
    pub fft_ocean_h0_cs: CompiledShader,
    pub fft_ocean_time_cs: CompiledShader,
    pub fft_ocean_ifft_cs: CompiledShader,
    pub fft_ocean_assemble_cs: CompiledShader,
    pub atmo_multiscatter_cs: CompiledShader,
    pub cloud_noise_bake_cs: CompiledShader,
    pub froxel_inject_ultra_cs: CompiledShader,
    pub scene_color_mips_cs: CompiledShader,
    pub ssr_trace_ultra_cs: CompiledShader,
    pub ssgi_trace_ultra_cs: CompiledShader,
    pub ultra_aov_view_cs: CompiledShader,
    pub ui_component_vs: CompiledShader,
    pub ui_component_fs: CompiledShader,
}

fn compile_pair(
    shaders_dir: &Path,
    common_dir: &Path,
    rel: &str,
) -> Result<(CompiledShader, CompiledShader), ShaderCookError> {
    let p = shaders_dir.join(rel);
    let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[common_dir])?;
    let fs = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[common_dir])?;
    Ok((vs, fs))
}

fn compile_cs(shaders_dir: &Path, rel: &str) -> Result<CompiledShader, ShaderCookError> {
    compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute))
}

/// Compiles and `spirq`-reflects all additional shaders for `StoneAge Ultra` parity.
pub fn compile_ultra_renderer_extras(
    shaders_dir: &Path,
) -> Result<UltraRendererExtras, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let (gbuffer_skinned_vs, gbuffer_skinned_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/gbuffer_skinned.slang",
    )?;
    let (gbuffer_face_vs, gbuffer_face_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/gbuffer_character_face.slang",
    )?;
    let (gbuffer_foliage_vs, gbuffer_foliage_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/gbuffer_foliage_wind.slang",
    )?;
    let (gbuffer_landscape_vs, gbuffer_landscape_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/gbuffer_landscape_cdlod.slang",
    )?;
    let (gbuffer_triplanar_vs, gbuffer_triplanar_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/gbuffer_triplanar.slang",
    )?;
    let (water_surface_ultra_vs, water_surface_ultra_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/water_surface_ultra.slang",
    )?;
    let (ocean_projected_vs, ocean_projected_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/ocean_projected.slang",
    )?;
    let (shadow_depth_vs, shadow_depth_fs) =
        compile_pair(shaders_dir, &common_dir, "slang/passes/shadow_depth.slang")?;
    let (shadow_depth_skinned_vs, shadow_depth_skinned_fs) = compile_pair(
        shaders_dir,
        &common_dir,
        "slang/passes/shadow_depth_skinned.slang",
    )?;
    let (ui_component_vs, ui_component_fs) =
        compile_pair(shaders_dir, &common_dir, "slang/passes/ui_component.slang")?;

    Ok(UltraRendererExtras {
        gbuffer_skinned_vs,
        gbuffer_skinned_fs,
        gbuffer_face_vs,
        gbuffer_face_fs,
        gbuffer_foliage_vs,
        gbuffer_foliage_fs,
        gbuffer_landscape_vs,
        gbuffer_landscape_fs,
        gbuffer_triplanar_vs,
        gbuffer_triplanar_fs,
        water_surface_ultra_vs,
        water_surface_ultra_fs,
        ocean_projected_vs,
        ocean_projected_fs,
        shadow_depth_vs,
        shadow_depth_fs,
        shadow_depth_skinned_vs,
        shadow_depth_skinned_fs,
        hiz_cull_ultra_cs: compile_cs(shaders_dir, "glsl/culling/hiz_cull_ultra.comp")?,
        brdf_lut_cs: compile_cs(shaders_dir, "glsl/lighting/brdf_lut.comp")?,
        sky_cubemap_gen_cs: compile_cs(shaders_dir, "glsl/lighting/sky_cubemap_gen.comp")?,
        cluster_cull_cs: compile_cs(shaders_dir, "glsl/lighting/cluster_cull.comp")?,
        fft_ocean_h0_cs: compile_cs(shaders_dir, "glsl/ocean/fft_ocean_h0.comp")?,
        fft_ocean_time_cs: compile_cs(shaders_dir, "glsl/ocean/fft_ocean_time.comp")?,
        fft_ocean_ifft_cs: compile_cs(shaders_dir, "glsl/ocean/fft_ocean_ifft.comp")?,
        fft_ocean_assemble_cs: compile_cs(shaders_dir, "glsl/ocean/fft_ocean_assemble.comp")?,
        atmo_multiscatter_cs: compile_cs(shaders_dir, "glsl/atmosphere/atmo_multiscatter.comp")?,
        cloud_noise_bake_cs: compile_cs(shaders_dir, "glsl/atmosphere/cloud_noise_bake.comp")?,
        froxel_inject_ultra_cs: compile_cs(
            shaders_dir,
            "glsl/volumetrics/froxel_inject_ultra.comp",
        )?,
        scene_color_mips_cs: compile_cs(shaders_dir, "glsl/lighting/scene_color_mips.comp")?,
        ssr_trace_ultra_cs: compile_cs(shaders_dir, "glsl/lighting/ssr_trace_ultra.comp")?,
        ssgi_trace_ultra_cs: compile_cs(shaders_dir, "glsl/lighting/ssgi_trace_ultra.comp")?,
        ultra_aov_view_cs: compile_cs(shaders_dir, "glsl/postfx/ultra_aov_view.comp")?,
        ui_component_vs,
        ui_component_fs,
    })
}
