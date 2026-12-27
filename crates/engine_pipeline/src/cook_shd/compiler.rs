use crate::cook_shd::ShaderCookError;
use crate::cook_shd::reflect::{
    ShaderReflection, reflect_and_validate_spirv, validate_graphics_pipeline_bindings,
};
use crate::cook_shd::toolchain::{
    ShaderToolchainStatus, glslang_binary, probe_shader_toolchain, slangc_binary,
};
use core_schema::Diagnostic;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const SPIRV_MAGIC: u32 = 0x0723_0203;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShaderFrontend {
    Slang,
    Glsl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

impl ShaderStage {
    fn slang_name(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }

    fn glslang_name(self) -> &'static str {
        match self {
            Self::Vertex => "vert",
            Self::Fragment => "frag",
            Self::Compute => "comp",
        }
    }
}

/// Compiled and `spirq`-validated SPIR-V module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledShader {
    pub frontend: ShaderFrontend,
    pub stage: ShaderStage,
    pub source_path: String,
    pub entry_point: String,
    pub blake3_hex: String,
    pub word_count: usize,
    pub reflection: ShaderReflection,
    #[serde(skip_serializing)]
    pub spirv_words: Vec<u32>,
}

/// Summary report emitted when validating both Slang and GLSL frontends (`ADR-002`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DualShaderVerificationReport {
    pub toolchain: ShaderToolchainStatus,
    pub slang_vertex: ShaderReflection,
    pub slang_vertex_blake3: String,
    pub slang_fragment: ShaderReflection,
    pub slang_fragment_blake3: String,
    pub glsl_compute: ShaderReflection,
    pub glsl_compute_blake3: String,
    pub pipeline_diagnostics: Vec<Diagnostic>,
}

fn next_temp_spv_path(tag: &str) -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("ubuntunux_shd_{tag}_{pid}_{id}.spv"))
}

fn read_and_decode_spirv(
    spv_path: &Path,
    source_label: &str,
) -> Result<(Vec<u32>, String), ShaderCookError> {
    let bytes = fs::read(spv_path).map_err(|err| ShaderCookError::Io {
        path: spv_path.display().to_string(),
        detail: err.to_string(),
    })?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(ShaderCookError::InvalidSpirv {
            path: source_label.to_owned(),
            reason: format!(
                "SPIR-V byte length {} is empty or not divisible by 4",
                bytes.len()
            ),
        });
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(ShaderCookError::InvalidSpirv {
            path: source_label.to_owned(),
            reason: format!(
                "unexpected SPIR-V magic 0x{:08x} (expected 0x{SPIRV_MAGIC:08x})",
                words[0]
            ),
        });
    }
    let digest = blake3::hash(&bytes).to_hex().to_string();
    Ok((words, digest))
}

/// Compiles a Slang (`*.slang`) shader into SPIR-V 1.5 with column-major matrices
/// and validates it via `spirq` reflection.
pub fn compile_slang(
    path: &Path,
    entry: &str,
    stage: ShaderStage,
    include_dirs: &[&Path],
) -> Result<CompiledShader, ShaderCookError> {
    let slangc = slangc_binary()?;
    let tmp_spv = next_temp_spv_path("slang");
    let source_label = format!("{}::{entry}", path.display());

    let mut cmd = Command::new(&slangc);
    cmd.arg(path)
        .args(["-target", "spirv"])
        .args(["-profile", "spirv_1_5"])
        .arg("-fvk-use-entrypoint-name")
        .arg("-matrix-layout-column-major")
        .args(["-entry", entry])
        .args(["-stage", stage.slang_name()]);
    for dir in include_dirs {
        cmd.arg("-I").arg(dir);
    }
    cmd.arg("-o").arg(&tmp_spv);

    let output = cmd.output().map_err(|err| ShaderCookError::Io {
        path: slangc.display().to_string(),
        detail: err.to_string(),
    })?;
    if !output.status.success() {
        let _ = fs::remove_file(&tmp_spv);
        return Err(ShaderCookError::CompileFailed {
            path: source_label,
            stderr: format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .trim()
            .to_owned(),
        });
    }

    let read_res = read_and_decode_spirv(&tmp_spv, &source_label);
    let _ = fs::remove_file(&tmp_spv);
    let (spirv_words, blake3_hex) = read_res?;
    let reflection = reflect_and_validate_spirv(&spirv_words, &source_label)?;

    Ok(CompiledShader {
        frontend: ShaderFrontend::Slang,
        stage,
        source_path: path.display().to_string(),
        entry_point: reflection.entry_point.clone(),
        blake3_hex,
        word_count: spirv_words.len(),
        reflection,
        spirv_words,
    })
}

/// Compiles a GLSL (`*.glsl`, `*.comp`, `*.vert`, `*.frag`) shader into Vulkan 1.3 SPIR-V
/// and validates it via `spirq` reflection.
pub fn compile_glsl(
    path: &Path,
    stage_override: Option<ShaderStage>,
) -> Result<CompiledShader, ShaderCookError> {
    let glslang = glslang_binary()?;
    let tmp_spv = next_temp_spv_path("glsl");
    let source_label = path.display().to_string();

    let mut cmd = Command::new(&glslang);
    cmd.arg("-V").args(["--target-env", "vulkan1.3"]);
    if let Some(stage) = stage_override {
        cmd.arg("-S").arg(stage.glslang_name());
    }
    cmd.arg(path).arg("-o").arg(&tmp_spv);

    let output = cmd.output().map_err(|err| ShaderCookError::Io {
        path: glslang.display().to_string(),
        detail: err.to_string(),
    })?;
    if !output.status.success() {
        let _ = fs::remove_file(&tmp_spv);
        return Err(ShaderCookError::CompileFailed {
            path: source_label,
            stderr: format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .trim()
            .to_owned(),
        });
    }

    let read_res = read_and_decode_spirv(&tmp_spv, &source_label);
    let _ = fs::remove_file(&tmp_spv);
    let (spirv_words, blake3_hex) = read_res?;
    let reflection = reflect_and_validate_spirv(&spirv_words, &source_label)?;
    let stage = stage_override.unwrap_or(match reflection.execution_model.as_str() {
        "Vertex" => ShaderStage::Vertex,
        "Fragment" => ShaderStage::Fragment,
        _ => ShaderStage::Compute,
    });

    Ok(CompiledShader {
        frontend: ShaderFrontend::Glsl,
        stage,
        source_path: source_label,
        entry_point: reflection.entry_point.clone(),
        blake3_hex,
        word_count: spirv_words.len(),
        reflection,
        spirv_words,
    })
}

/// Compiles the default Slang PBR static-mesh vertex/fragment pair.
pub fn compile_default_static_pbr(
    shaders_dir: &Path,
) -> Result<(CompiledShader, CompiledShader), ShaderCookError> {
    let common_dir = shaders_dir.join("slang/common");
    let pbr_path = shaders_dir.join("slang/passes/static_pbr.slang");
    let vs = compile_slang(&pbr_path, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
    let fs = compile_slang(&pbr_path, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
    let link_diags = validate_graphics_pipeline_bindings(&vs.reflection, &fs.reflection);
    if !link_diags.is_empty() {
        return Err(ShaderCookError::ValidationFailed {
            path: pbr_path.display().to_string(),
            diagnostics: link_diags,
        });
    }
    Ok((vs, fs))
}

/// Compiles and reflects both Slang (`static_pbr.slang`) and GLSL (`tonemap_luma.comp`)
/// reference shaders to verify the dual-frontend SPIR-V pipeline (`ADR-002`).
pub fn verify_dual_frontend_shaders(
    shaders_dir: &Path,
) -> Result<DualShaderVerificationReport, ShaderCookError> {
    let toolchain = probe_shader_toolchain()?;
    let (vs, fs) = compile_default_static_pbr(shaders_dir)?;
    let glsl_path = shaders_dir.join("glsl/postfx/tonemap_luma.comp");
    let comp = compile_glsl(&glsl_path, Some(ShaderStage::Compute))?;
    let pipeline_diagnostics = validate_graphics_pipeline_bindings(&vs.reflection, &fs.reflection);
    Ok(DualShaderVerificationReport {
        toolchain,
        slang_vertex: vs.reflection,
        slang_vertex_blake3: vs.blake3_hex,
        slang_fragment: fs.reflection,
        slang_fragment_blake3: fs.blake3_hex,
        glsl_compute: comp.reflection,
        glsl_compute_blake3: comp.blake3_hex,
        pipeline_diagnostics,
    })
}
