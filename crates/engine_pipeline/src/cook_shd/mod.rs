mod compiler;
mod export;
mod reflect;
mod suite;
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
pub use suite::{Phase3ShaderSuiteReport, compile_lookdev_postfx, compile_phase3_shader_suite};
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
