mod compiler;
mod export;
mod reflect;
mod suite;
mod suite_fx;
mod suite_ultra;
mod toolchain;

pub use compiler::{
    CompiledShader, DualShaderVerificationReport, ShaderFrontend, ShaderStage,
    compile_default_static_pbr, compile_glsl, compile_slang, verify_dual_frontend_shaders,
};
pub use export::{
    SHADER_REFLECT_SCHEMA_VERSION, ShaderReflectArtifact, cook_shader_suite_to_dir,
    cook_shader_to_disk, write_compiled_shader_artifacts,
};
pub use reflect::{
    DescriptorBindingInfo, InterfaceVarInfo, MAX_PUSH_CONSTANT_BYTES, ShaderReflection,
    StructMemberLayout, reflect_and_validate_spirv, validate_graphics_pipeline_bindings,
};
pub use suite::{
    Phase3ShaderSuiteReport, Phase7bCoreBinaries, Phase7bShaderSuiteReport, Phase7cCoreBinaries,
    Phase7cShaderSuiteReport, Phase7dCoreBinaries, Phase7dShaderSuiteReport, Phase7eCoreBinaries,
    Phase7eShaderSuiteReport, Phase7fCoreBinaries, Phase7fShaderSuiteReport, compile_aov_inspector,
    compile_lookdev_postfx, compile_phase3_shader_suite, compile_phase7b_core_binaries,
    compile_phase7b_shader_suite, compile_phase7c_core_binaries, compile_phase7c_shader_suite,
    compile_phase7d_core_binaries, compile_phase7d_shader_suite, compile_phase7e_core_binaries,
    compile_phase7e_shader_suite, compile_phase7f_core_binaries, compile_phase7f_shader_suite,
};
pub use suite_fx::{
    Phase9bCoreBinaries, Phase9bShaderSuiteReport, compile_full_graphics_extras,
    compile_phase9b_core_binaries, compile_phase9b_shader_suite,
};
pub use suite_ultra::{UltraRendererExtras, compile_ultra_renderer_extras};
pub use toolchain::{PINNED_SLANG_VERSION, ShaderToolchainStatus, probe_shader_toolchain};

use core_schema::Diagnostic;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ShaderCookError {
    #[error("shader compiler '{tool}' not found ({hint})")]
    ToolchainMissing { tool: &'static str, hint: String },
    #[error("failed to compile shader '{path}': {stderr}")]
    CompileFailed { path: String, stderr: String },
    #[error("invalid SPIR-V binary for '{path}': {reason}")]
    InvalidSpirv { path: String, reason: String },
    #[error("SPIR-V reflection failed for '{path}': {reason}")]
    ReflectionFailed { path: String, reason: String },
    #[error("shader validation failed for '{path}' with {} error(s)", .diagnostics.len())]
    ValidationFailed {
        path: String,
        diagnostics: Vec<Diagnostic>,
    },
    #[error("IO error at '{path}': {detail}")]
    Io { path: String, detail: String },
}
