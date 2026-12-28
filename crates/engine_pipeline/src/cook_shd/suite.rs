use crate::cook_shd::ShaderCookError;
use crate::cook_shd::ShaderStage;
use crate::cook_shd::compiler::{
    CompiledShader, compile_default_static_pbr, compile_glsl, compile_slang,
};
use crate::cook_shd::reflect::{ShaderReflection, validate_graphics_pipeline_bindings};
use core_schema::Diagnostic;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Full Phase 3 dual-frontend shader compilation & `spirq` reflection suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase3ShaderSuiteReport {
    pub shaders_compiled: usize,
    pub slang_modules: Vec<String>,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiles the runtime Look-Dev post-processing GLSL compute shader (`lookdev_postfx.comp`).
pub fn compile_lookdev_postfx(shaders_dir: &Path) -> Result<CompiledShader, ShaderCookError> {
    let path = shaders_dir.join("glsl/postfx/lookdev_postfx.comp");
    compile_glsl(&path, Some(ShaderStage::Compute))
}

/// Compiles the live RenderGraph AOV Inspector GLSL compute shader (`aov_inspector.comp`).
pub fn compile_aov_inspector(shaders_dir: &Path) -> Result<CompiledShader, ShaderCookError> {
    let path = shaders_dir.join("glsl/postfx/aov_inspector.comp");
    compile_glsl(&path, Some(ShaderStage::Compute))
}

/// Phase 7-B G-Buffer + Hi-Z Indirect Draw dual-frontend shader suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase7bShaderSuiteReport {
    pub shaders_compiled: usize,
    pub slang_modules: Vec<String>,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V artifacts needed to execute the Phase 7-B G-Buffer + Hi-Z pipeline.
pub struct Phase7bCoreBinaries {
    pub standard_vs: CompiledShader,
    pub standard_fs: CompiledShader,
    pub foliage_vs: CompiledShader,
    pub foliage_fs: CompiledShader,
    pub generate_min_z_cs: CompiledShader,
    pub hiz_cull_cs: CompiledShader,
}

/// Compiles the runtime G-Buffer + Hi-Z Indirect shaders directly into SPIR-V binaries.
pub fn compile_phase7b_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase7bCoreBinaries, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let std_path = shaders_dir.join("slang/passes/gbuffer_standard.slang");
    let fol_path = shaders_dir.join("slang/passes/gbuffer_foliage_wind.slang");
    Ok(Phase7bCoreBinaries {
        standard_vs: compile_slang(&std_path, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        standard_fs: compile_slang(&std_path, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
        foliage_vs: compile_slang(&fol_path, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        foliage_fs: compile_slang(&fol_path, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
        generate_min_z_cs: compile_glsl(
            &shaders_dir.join("glsl/culling/generate_min_z.comp"),
            Some(ShaderStage::Compute),
        )?,
        hiz_cull_cs: compile_glsl(
            &shaders_dir.join("glsl/culling/hiz_cull.comp"),
            Some(ShaderStage::Compute),
        )?,
    })
}

/// Compiles and `spirq`-reflects all 14 Phase 7-B shaders (6 Slang G-Buffer pairs + 2 Hi-Z GLSL compute).
pub fn compile_phase7b_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase7bShaderSuiteReport, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let mut diagnostics = Vec::new();
    let mut reflections = Vec::new();
    let mut slang_modules = Vec::new();
    let mut glsl_modules = Vec::new();

    let slang_pairs = [
        "slang/passes/gbuffer_standard.slang",
        "slang/passes/gbuffer_skinned.slang",
        "slang/passes/gbuffer_triplanar.slang",
        "slang/passes/gbuffer_landscape_cdlod.slang",
        "slang/passes/gbuffer_foliage_wind.slang",
        "slang/passes/gbuffer_character_face.slang",
    ];
    for rel in slang_pairs {
        let p = shaders_dir.join(rel);
        let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
        let fs = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
        diagnostics.extend(validate_graphics_pipeline_bindings(
            &vs.reflection,
            &fs.reflection,
        ));
        slang_modules.push(format!("{rel}::vs_main"));
        slang_modules.push(format!("{rel}::fs_main"));
        reflections.push(vs.reflection);
        reflections.push(fs.reflection);
    }

    for rel in [
        "glsl/culling/generate_min_z.comp",
        "glsl/culling/hiz_cull.comp",
    ] {
        let cs = compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute))?;
        glsl_modules.push(rel.to_owned());
        reflections.push(cs.reflection);
    }

    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);

    Ok(Phase7bShaderSuiteReport {
        shaders_compiled: reflections.len(),
        slang_modules,
        glsl_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}

/// Phase 7-C Deferred Decals, GTAO/SSR/SSGI, Dynamic Cubemap IBL & Multi-Light Deferred suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase7cShaderSuiteReport {
    pub shaders_compiled: usize,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V binaries needed to run the Phase 7-C deferred lighting pipeline.
pub struct Phase7cCoreBinaries {
    pub deferred_decal_cs: CompiledShader,
    pub gtao_bent_normal_cs: CompiledShader,
    pub ssr_trace_cs: CompiledShader,
    pub ssgi_trace_cs: CompiledShader,
    pub blend_cube_map_cs: CompiledShader,
    pub convolve_cube_map_cs: CompiledShader,
    pub prefilter_cube_map_cs: CompiledShader,
    pub deferred_lighting_cs: CompiledShader,
}

const PHASE7C_GLSL_MODULES: [&str; 8] = [
    "glsl/lighting/deferred_decal.comp",
    "glsl/lighting/gtao_bent_normal.comp",
    "glsl/lighting/ssr_trace.comp",
    "glsl/lighting/ssgi_trace.comp",
    "glsl/lighting/blend_cube_map.comp",
    "glsl/lighting/convolve_cube_map.comp",
    "glsl/lighting/prefilter_cube_map.comp",
    "glsl/lighting/deferred_lighting.comp",
];

/// Compiles all 8 Phase 7-C GLSL compute shaders into runtime SPIR-V binaries.
pub fn compile_phase7c_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase7cCoreBinaries, ShaderCookError> {
    let c = |rel: &str| compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute));
    Ok(Phase7cCoreBinaries {
        deferred_decal_cs: c(PHASE7C_GLSL_MODULES[0])?,
        gtao_bent_normal_cs: c(PHASE7C_GLSL_MODULES[1])?,
        ssr_trace_cs: c(PHASE7C_GLSL_MODULES[2])?,
        ssgi_trace_cs: c(PHASE7C_GLSL_MODULES[3])?,
        blend_cube_map_cs: c(PHASE7C_GLSL_MODULES[4])?,
        convolve_cube_map_cs: c(PHASE7C_GLSL_MODULES[5])?,
        prefilter_cube_map_cs: c(PHASE7C_GLSL_MODULES[6])?,
        deferred_lighting_cs: c(PHASE7C_GLSL_MODULES[7])?,
    })
}

/// Compiles and `spirq`-reflects all 8 Phase 7-C lighting GLSL compute shaders.
pub fn compile_phase7c_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase7cShaderSuiteReport, ShaderCookError> {
    let mut reflections = Vec::new();
    let mut glsl_modules = Vec::new();
    let mut diagnostics = Vec::new();
    for rel in PHASE7C_GLSL_MODULES {
        let cs = compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute))?;
        glsl_modules.push(rel.to_owned());
        if cs.reflection.push_constant_bytes > crate::cook_shd::MAX_PUSH_CONSTANT_BYTES {
            diagnostics.push(Diagnostic::error(
                "SHADER_PUSH_CONSTANT_OVERFLOW",
                rel,
                format!(
                    "{rel} push constant {}B exceeds 128B",
                    cs.reflection.push_constant_bytes
                ),
                "Move large uniforms into a UBO or SSBO so push constants stay <= 128B.",
            ));
        }
        reflections.push(cs.reflection);
    }
    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);
    Ok(Phase7cShaderSuiteReport {
        shaders_compiled: reflections.len(),
        glsl_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}

/// Phase 7-D Bruneton Atmosphere, 3D Froxel Fog, FFT Ocean & Unified Water/FX suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase7dShaderSuiteReport {
    pub shaders_compiled: usize,
    pub slang_modules: Vec<String>,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V artifacts needed to run the Phase 7-D environment/water/FX pipeline.
pub struct Phase7dCoreBinaries {
    pub atmo_transmittance_cs: CompiledShader,
    pub atmo_irradiance_cs: CompiledShader,
    pub atmo_scattering_cs: CompiledShader,
    pub atmo_sky_composite_cs: CompiledShader,
    pub froxel_inject_cs: CompiledShader,
    pub froxel_integrate_cs: CompiledShader,
    pub fft_ocean_spectrum_cs: CompiledShader,
    pub water_vs: CompiledShader,
    pub water_fs: CompiledShader,
    pub fx_vs: CompiledShader,
    pub fx_fs: CompiledShader,
}

const PHASE7D_GLSL_MODULES: [&str; 7] = [
    "glsl/atmosphere/atmo_transmittance.comp",
    "glsl/atmosphere/atmo_irradiance.comp",
    "glsl/atmosphere/atmo_scattering.comp",
    "glsl/atmosphere/atmo_sky_composite.comp",
    "glsl/volumetrics/froxel_inject.comp",
    "glsl/volumetrics/froxel_integrate.comp",
    "glsl/ocean/fft_ocean_spectrum.comp",
];

/// Compiles all 11 Phase 7-D shaders into runtime SPIR-V binaries.
pub fn compile_phase7d_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase7dCoreBinaries, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let c = |rel: &str| compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute));
    let wp = shaders_dir.join("slang/passes/water_surface.slang");
    let fp = shaders_dir.join("slang/passes/forward_stylized_fx.slang");
    Ok(Phase7dCoreBinaries {
        atmo_transmittance_cs: c(PHASE7D_GLSL_MODULES[0])?,
        atmo_irradiance_cs: c(PHASE7D_GLSL_MODULES[1])?,
        atmo_scattering_cs: c(PHASE7D_GLSL_MODULES[2])?,
        atmo_sky_composite_cs: c(PHASE7D_GLSL_MODULES[3])?,
        froxel_inject_cs: c(PHASE7D_GLSL_MODULES[4])?,
        froxel_integrate_cs: c(PHASE7D_GLSL_MODULES[5])?,
        fft_ocean_spectrum_cs: c(PHASE7D_GLSL_MODULES[6])?,
        water_vs: compile_slang(&wp, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        water_fs: compile_slang(&wp, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
        fx_vs: compile_slang(&fp, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        fx_fs: compile_slang(&fp, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
    })
}

/// Compiles and `spirq`-reflects all 11 Phase 7-D shaders (7 GLSL compute + 2 Slang VS/FS pairs).
pub fn compile_phase7d_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase7dShaderSuiteReport, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let mut diagnostics = Vec::new();
    let mut reflections = Vec::new();
    let mut slang_modules = Vec::new();
    let mut glsl_modules = Vec::new();

    for rel in [
        "slang/passes/water_surface.slang",
        "slang/passes/forward_stylized_fx.slang",
    ] {
        let p = shaders_dir.join(rel);
        let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
        let fs = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
        diagnostics.extend(validate_graphics_pipeline_bindings(
            &vs.reflection,
            &fs.reflection,
        ));
        slang_modules.push(format!("{rel}::vs_main"));
        slang_modules.push(format!("{rel}::fs_main"));
        reflections.push(vs.reflection);
        reflections.push(fs.reflection);
    }

    for rel in PHASE7D_GLSL_MODULES {
        let cs = compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute))?;
        if cs.reflection.push_constant_bytes > crate::cook_shd::MAX_PUSH_CONSTANT_BYTES {
            diagnostics.push(Diagnostic::error(
                "SHADER_PUSH_CONSTANT_OVERFLOW",
                rel,
                format!(
                    "{rel} push constant {}B exceeds 128B",
                    cs.reflection.push_constant_bytes
                ),
                "Move large uniforms into a UBO or SSBO so push constants stay <= 128B.",
            ));
        }
        glsl_modules.push(rel.to_owned());
        reflections.push(cs.reflection);
    }

    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);

    Ok(Phase7dShaderSuiteReport {
        shaders_compiled: reflections.len(),
        slang_modules,
        glsl_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}

/// Phase 7-E TAAU+RCAS & Cinematic/Artistic Post-FX suite report (10 GLSL compute shaders).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase7eShaderSuiteReport {
    pub shaders_compiled: usize,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V binaries needed to run the Phase 7-E Post-FX & TAAU+RCAS chain.
pub struct Phase7eCoreBinaries {
    pub taau_resolve_cs: CompiledShader,
    pub rcas_hdr_cs: CompiledShader,
    pub motion_blur_cs: CompiledShader,
    pub bokeh_dof_cs: CompiledShader,
    pub bloom_dual_filter_cs: CompiledShader,
    pub god_rays_cs: CompiledShader,
    pub auto_exposure_cs: CompiledShader,
    pub tonemap_grade_cs: CompiledShader,
    pub stylized_outline_cs: CompiledShader,
    pub retro_16bit_cs: CompiledShader,
}

const PHASE7E_GLSL_MODULES: [&str; 10] = [
    "glsl/postfx/taau_resolve.comp",
    "glsl/postfx/rcas_hdr.comp",
    "glsl/postfx/motion_blur.comp",
    "glsl/postfx/bokeh_dof.comp",
    "glsl/postfx/bloom_dual_filter.comp",
    "glsl/postfx/god_rays.comp",
    "glsl/postfx/auto_exposure.comp",
    "glsl/postfx/tonemap_grade.comp",
    "glsl/postfx/stylized_outline.comp",
    "glsl/postfx/retro_16bit.comp",
];

/// Compiles all 10 Phase 7-E GLSL Post-FX compute shaders into runtime SPIR-V binaries.
pub fn compile_phase7e_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase7eCoreBinaries, ShaderCookError> {
    let c = |rel: &str| compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute));
    Ok(Phase7eCoreBinaries {
        taau_resolve_cs: c(PHASE7E_GLSL_MODULES[0])?,
        rcas_hdr_cs: c(PHASE7E_GLSL_MODULES[1])?,
        motion_blur_cs: c(PHASE7E_GLSL_MODULES[2])?,
        bokeh_dof_cs: c(PHASE7E_GLSL_MODULES[3])?,
        bloom_dual_filter_cs: c(PHASE7E_GLSL_MODULES[4])?,
        god_rays_cs: c(PHASE7E_GLSL_MODULES[5])?,
        auto_exposure_cs: c(PHASE7E_GLSL_MODULES[6])?,
        tonemap_grade_cs: c(PHASE7E_GLSL_MODULES[7])?,
        stylized_outline_cs: c(PHASE7E_GLSL_MODULES[8])?,
        retro_16bit_cs: c(PHASE7E_GLSL_MODULES[9])?,
    })
}

/// Compiles and `spirq`-reflects all 10 Phase 7-E Post-FX compute shaders.
pub fn compile_phase7e_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase7eShaderSuiteReport, ShaderCookError> {
    let mut reflections = Vec::new();
    let mut glsl_modules = Vec::new();
    let mut diagnostics = Vec::new();
    for rel in PHASE7E_GLSL_MODULES {
        let cs = compile_glsl(&shaders_dir.join(rel), Some(ShaderStage::Compute))?;
        if cs.reflection.push_constant_bytes > crate::cook_shd::MAX_PUSH_CONSTANT_BYTES {
            diagnostics.push(Diagnostic::error(
                "SHADER_PUSH_CONSTANT_OVERFLOW",
                rel,
                format!(
                    "{rel} push constant {}B exceeds 128B",
                    cs.reflection.push_constant_bytes
                ),
                "Move large uniforms into a UBO or SSBO so push constants stay <= 128B.",
            ));
        }
        glsl_modules.push(rel.to_owned());
        reflections.push(cs.reflection);
    }
    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);
    Ok(Phase7eShaderSuiteReport {
        shaders_compiled: reflections.len(),
        glsl_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}

/// Phase 7-F Native `1.0x` GPU Overlay (`sprite_2d` + `debug_wire`) shader suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase7fShaderSuiteReport {
    pub shaders_compiled: usize,
    pub slang_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V artifacts for the native `1.0x` GPU overlay (`UI`/`swash`/`Sprite2D`/`DebugWire`).
pub struct Phase7fCoreBinaries {
    pub sprite_2d_vs: CompiledShader,
    pub sprite_2d_fs: CompiledShader,
    pub debug_wire_vs: CompiledShader,
    pub debug_wire_fs: CompiledShader,
}

/// Compiles all 4 Phase 7-F Slang overlay shader stages into runtime SPIR-V binaries.
pub fn compile_phase7f_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase7fCoreBinaries, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let sp = shaders_dir.join("slang/passes/sprite_2d.slang");
    let dw = shaders_dir.join("slang/passes/debug_wire.slang");
    Ok(Phase7fCoreBinaries {
        sprite_2d_vs: compile_slang(&sp, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        sprite_2d_fs: compile_slang(&sp, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
        debug_wire_vs: compile_slang(&dw, "vs_main", ShaderStage::Vertex, &[&common_dir])?,
        debug_wire_fs: compile_slang(&dw, "fs_main", ShaderStage::Fragment, &[&common_dir])?,
    })
}

/// Compiles and `spirq`-reflects all 4 Phase 7-F Slang overlay modules.
pub fn compile_phase7f_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase7fShaderSuiteReport, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let mut diagnostics = Vec::new();
    let mut reflections = Vec::new();
    let mut slang_modules = Vec::new();

    for rel in [
        "slang/passes/sprite_2d.slang",
        "slang/passes/debug_wire.slang",
    ] {
        let p = shaders_dir.join(rel);
        let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
        let fs = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
        diagnostics.extend(validate_graphics_pipeline_bindings(
            &vs.reflection,
            &fs.reflection,
        ));
        slang_modules.push(format!("{rel}::vs_main"));
        slang_modules.push(format!("{rel}::fs_main"));
        reflections.push(vs.reflection);
        reflections.push(fs.reflection);
    }

    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);

    Ok(Phase7fShaderSuiteReport {
        shaders_compiled: reflections.len(),
        slang_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}

/// Compiles and `spirq`-reflects every Slang and GLSL shader in the Phase 3 suite (`ADR-002`).
pub fn compile_phase3_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase3ShaderSuiteReport, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let mut diagnostics = Vec::new();
    let mut reflections = Vec::new();
    let mut slang_modules = Vec::new();
    let mut glsl_modules = Vec::new();

    // 1. Static PBR (already verified in Phase 0-B)
    let (static_vs, static_fs) = compile_default_static_pbr(shaders_dir)?;
    slang_modules.push("static_pbr.slang::vs_main".to_owned());
    slang_modules.push("static_pbr.slang::fs_main".to_owned());
    reflections.push(static_vs.reflection);
    reflections.push(static_fs.reflection);

    // 2. Remaining Phase 3 Slang surface/2D passes
    let slang_pairs = [
        "slang/passes/skinned_pbr.slang",
        "slang/passes/landscape_cdlod.slang",
        "slang/passes/sprite_2d.slang",
    ];
    for rel in slang_pairs {
        let p = shaders_dir.join(rel);
        let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
        let fs = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
        diagnostics.extend(validate_graphics_pipeline_bindings(
            &vs.reflection,
            &fs.reflection,
        ));
        slang_modules.push(format!("{rel}::vs_main"));
        slang_modules.push(format!("{rel}::fs_main"));
        reflections.push(vs.reflection);
        reflections.push(fs.reflection);
    }

    // 3. Pass-independent GLSL compute shaders
    let glsl_compute_paths = [
        "glsl/postfx/tonemap_luma.comp",
        "glsl/postfx/lookdev_postfx.comp",
        "glsl/culling/hiz_cull.comp",
        "glsl/volumetrics/froxel_fog.comp",
        "glsl/ocean/fft_ocean.comp",
    ];
    for rel in glsl_compute_paths {
        let p = shaders_dir.join(rel);
        let cs = compile_glsl(&p, Some(ShaderStage::Compute))?;
        glsl_modules.push(rel.to_owned());
        reflections.push(cs.reflection);
    }

    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);

    Ok(Phase3ShaderSuiteReport {
        shaders_compiled: reflections.len(),
        slang_modules,
        glsl_modules,
        max_push_constant_bytes,
        reflections,
        diagnostics,
    })
}
