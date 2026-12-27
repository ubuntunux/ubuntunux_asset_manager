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
