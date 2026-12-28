use crate::cook_shd::ShaderCookError;
use crate::cook_shd::ShaderStage;
use crate::cook_shd::compiler::{CompiledShader, compile_glsl, compile_slang};
use crate::cook_shd::reflect::{ShaderReflection, validate_graphics_pipeline_bindings};
use core_schema::Diagnostic;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Phase 9-B GPU particle compute + forward translucent ribbon trail shader suite report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Phase9bShaderSuiteReport {
    pub shaders_compiled: usize,
    pub slang_modules: Vec<String>,
    pub glsl_modules: Vec<String>,
    pub max_push_constant_bytes: u32,
    pub reflections: Vec<ShaderReflection>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Compiled SPIR-V artifacts needed to run `ParticlesFxPass` (`Phase 9-B`).
pub struct Phase9bCoreBinaries {
    pub particle_sim_cs: CompiledShader,
    pub fx_translucent_vs: CompiledShader,
    pub fx_translucent_fs: CompiledShader,
    pub report: Phase9bShaderSuiteReport,
}

/// Compiles and `spirq`-reflects all Phase 9-B VFX shaders (`1` GLSL compute + `1` Slang VS/FS pair).
pub fn compile_phase9b_core_binaries(
    shaders_dir: &Path,
) -> Result<Phase9bCoreBinaries, ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let particle_sim_cs = compile_glsl(
        &shaders_dir.join("glsl/fx/particle_sim.comp"),
        Some(ShaderStage::Compute),
    )?;
    let fx_path = shaders_dir.join("slang/passes/fx_translucent.slang");
    let fx_translucent_vs =
        compile_slang(&fx_path, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
    let fx_translucent_fs =
        compile_slang(&fx_path, "fs_main", ShaderStage::Fragment, &[&common_dir])?;

    let diagnostics = validate_graphics_pipeline_bindings(
        &fx_translucent_vs.reflection,
        &fx_translucent_fs.reflection,
    );
    let reflections = vec![
        particle_sim_cs.reflection.clone(),
        fx_translucent_vs.reflection.clone(),
        fx_translucent_fs.reflection.clone(),
    ];
    let max_push_constant_bytes = reflections
        .iter()
        .map(|r| r.push_constant_bytes)
        .max()
        .unwrap_or(0);
    let report = Phase9bShaderSuiteReport {
        shaders_compiled: reflections.len(),
        slang_modules: vec![
            "slang/passes/fx_translucent.slang::vs_main".to_owned(),
            "slang/passes/fx_translucent.slang::fs_main".to_owned(),
        ],
        glsl_modules: vec!["glsl/fx/particle_sim.comp".to_owned()],
        max_push_constant_bytes,
        reflections,
        diagnostics,
    };
    Ok(Phase9bCoreBinaries {
        particle_sim_cs,
        fx_translucent_vs,
        fx_translucent_fs,
        report,
    })
}

/// Compiles and returns only the [`Phase9bShaderSuiteReport`].
pub fn compile_phase9b_shader_suite(
    shaders_dir: &Path,
) -> Result<Phase9bShaderSuiteReport, ShaderCookError> {
    Ok(compile_phase9b_core_binaries(shaders_dir)?.report)
}

/// Compiles and `spirq`-reflects the additive HDR deferred lighting and
/// atmosphere+froxel deferred composite shaders used by the unified real-time pipeline.
pub fn compile_full_graphics_extras(
    shaders_dir: &Path,
) -> Result<(CompiledShader, CompiledShader), ShaderCookError> {
    let deferred_lit_hdr_cs = compile_glsl(
        &shaders_dir.join("glsl/lighting/deferred_lighting_hdr.comp"),
        Some(ShaderStage::Compute),
    )?;
    let atmo_deferred_composite_cs = compile_glsl(
        &shaders_dir.join("glsl/atmosphere/atmo_deferred_composite.comp"),
        Some(ShaderStage::Compute),
    )?;
    Ok((deferred_lit_hdr_cs, atmo_deferred_composite_cs))
}
