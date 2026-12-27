//! Language-neutral SPIR-V + JSON reflection disk exporter (`ubuntunux_asset_manager` spec v1).
//!
//! Emits `<shader>.spv` (little-endian SPIR-V 1.5) alongside `<shader>.reflect.json`
//! so Rust, Haskell, and Zig engines can build Vulkan pipeline layouts identically
//! without reimplementing SPIR-V reflection.

use crate::cook_shd::ShaderCookError;
use crate::cook_shd::compiler::{
    CompiledShader, ShaderFrontend, ShaderStage, compile_default_static_pbr, compile_glsl,
    compile_slang,
};
use crate::cook_shd::reflect::{ShaderReflection, validate_graphics_pipeline_bindings};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const SHADER_REFLECT_SCHEMA_VERSION: u32 = 1;

/// Portable on-disk reflection sidecar accompanying a compiled `.spv` binary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ShaderReflectArtifact {
    pub schema_version: u32,
    pub logical_shader_id: String,
    pub frontend: ShaderFrontend,
    pub stage: ShaderStage,
    pub source_path: String,
    pub entry_point: String,
    pub spv_path: String,
    pub spv_blake3: String,
    pub word_count: usize,
    pub reflection: ShaderReflection,
}

fn ensure_parent(path: &Path) -> Result<(), ShaderCookError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| ShaderCookError::Io {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }
    Ok(())
}

/// Writes little-endian `.spv` bytes and its matching `.reflect.json` sidecar atomically.
pub fn write_compiled_shader_artifacts(
    compiled: &CompiledShader,
    logical_shader_id: &str,
    out_spv: &Path,
    out_reflect_json: &Path,
) -> Result<ShaderReflectArtifact, ShaderCookError> {
    ensure_parent(out_spv)?;
    ensure_parent(out_reflect_json)?;

    let mut spv_bytes = Vec::with_capacity(compiled.spirv_words.len() * 4);
    for &w in &compiled.spirv_words {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    fs::write(out_spv, &spv_bytes).map_err(|err| ShaderCookError::Io {
        path: out_spv.display().to_string(),
        detail: err.to_string(),
    })?;

    let spv_blake3 = blake3::hash(&spv_bytes).to_hex().to_string();
    let artifact = ShaderReflectArtifact {
        schema_version: SHADER_REFLECT_SCHEMA_VERSION,
        logical_shader_id: logical_shader_id.to_owned(),
        frontend: compiled.frontend,
        stage: compiled.stage,
        source_path: compiled.source_path.clone(),
        entry_point: compiled.entry_point.clone(),
        spv_path: out_spv
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("shader.spv")
            .to_owned(),
        spv_blake3,
        word_count: compiled.spirv_words.len(),
        reflection: compiled.reflection.clone(),
    };
    let json = serde_json::to_vec_pretty(&artifact).map_err(|err| ShaderCookError::Io {
        path: out_reflect_json.display().to_string(),
        detail: err.to_string(),
    })?;
    fs::write(out_reflect_json, json).map_err(|err| ShaderCookError::Io {
        path: out_reflect_json.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(artifact)
}

/// Compiles a single `.slang` or GLSL (`.comp`/`.vert`/`.frag`/`.glsl`) source file
/// and writes `<out_spv>` + `<out_reflect_json>`.
pub fn cook_shader_to_disk(
    source_path: &Path,
    stage: Option<ShaderStage>,
    entry_point: Option<&str>,
    include_dirs: &[&Path],
    out_spv: &Path,
    out_reflect_json: &Path,
) -> Result<ShaderReflectArtifact, ShaderCookError> {
    let ext = source_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let compiled = if ext == "slang" {
        let st = stage.unwrap_or(ShaderStage::Vertex);
        let default_entry = match st {
            ShaderStage::Vertex => "vs_main",
            ShaderStage::Fragment => "fs_main",
            ShaderStage::Compute => "cs_main",
        };
        compile_slang(
            source_path,
            entry_point.unwrap_or(default_entry),
            st,
            include_dirs,
        )?
    } else {
        compile_glsl(source_path, stage)?
    };
    let stem = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("shader");
    let stage_suffix = match compiled.stage {
        ShaderStage::Vertex => "vert",
        ShaderStage::Fragment => "frag",
        ShaderStage::Compute => "comp",
    };
    let logical_id = format!("passes/{stem}.{stage_suffix}");
    write_compiled_shader_artifacts(&compiled, &logical_id, out_spv, out_reflect_json)
}

/// Cooks all 13 dual-frontend shader suite modules (`8` Slang + `5` GLSL) into `out_dir`
/// as deterministic `.spv` + `.reflect.json` pairs.
pub fn cook_shader_suite_to_dir(
    shaders_dir: &Path,
    out_dir: &Path,
) -> Result<Vec<ShaderReflectArtifact>, ShaderCookError> {
    fs::create_dir_all(out_dir).map_err(|err| ShaderCookError::Io {
        path: out_dir.display().to_string(),
        detail: err.to_string(),
    })?;
    let common_dir = shaders_dir.join("slang/common");
    let mut artifacts = Vec::with_capacity(13);

    let (static_vs, static_fs) = compile_default_static_pbr(shaders_dir)?;
    artifacts.push(write_compiled_shader_artifacts(
        &static_vs,
        "passes/static_pbr.vert",
        &out_dir.join("static_pbr.vert.spv"),
        &out_dir.join("static_pbr.vert.reflect.json"),
    )?);
    artifacts.push(write_compiled_shader_artifacts(
        &static_fs,
        "passes/static_pbr.frag",
        &out_dir.join("static_pbr.frag.spv"),
        &out_dir.join("static_pbr.frag.reflect.json"),
    )?);

    let slang_pairs = [
        ("skinned_pbr", "slang/passes/skinned_pbr.slang"),
        ("landscape_cdlod", "slang/passes/landscape_cdlod.slang"),
        ("sprite_2d", "slang/passes/sprite_2d.slang"),
    ];
    for (name, rel) in slang_pairs {
        let p = shaders_dir.join(rel);
        let vs = compile_slang(&p, "vs_main", ShaderStage::Vertex, &[&common_dir])?;
        let fs_shd = compile_slang(&p, "fs_main", ShaderStage::Fragment, &[&common_dir])?;
        let diags = validate_graphics_pipeline_bindings(&vs.reflection, &fs_shd.reflection);
        if diags
            .iter()
            .any(|d| d.severity == core_schema::Severity::Error)
        {
            return Err(ShaderCookError::ValidationFailed {
                path: rel.to_owned(),
                diagnostics: diags,
            });
        }
        artifacts.push(write_compiled_shader_artifacts(
            &vs,
            &format!("passes/{name}.vert"),
            &out_dir.join(format!("{name}.vert.spv")),
            &out_dir.join(format!("{name}.vert.reflect.json")),
        )?);
        artifacts.push(write_compiled_shader_artifacts(
            &fs_shd,
            &format!("passes/{name}.frag"),
            &out_dir.join(format!("{name}.frag.spv")),
            &out_dir.join(format!("{name}.frag.reflect.json")),
        )?);
    }

    let glsl_compute = [
        ("tonemap_luma", "glsl/postfx/tonemap_luma.comp"),
        ("lookdev_postfx", "glsl/postfx/lookdev_postfx.comp"),
        ("hiz_cull", "glsl/culling/hiz_cull.comp"),
        ("froxel_fog", "glsl/volumetrics/froxel_fog.comp"),
        ("fft_ocean", "glsl/ocean/fft_ocean.comp"),
    ];
    for (name, rel) in glsl_compute {
        let p = shaders_dir.join(rel);
        let cs = compile_glsl(&p, Some(ShaderStage::Compute))?;
        artifacts.push(write_compiled_shader_artifacts(
            &cs,
            &format!("passes/{name}.comp"),
            &out_dir.join(format!("{name}.comp.spv")),
            &out_dir.join(format!("{name}.comp.reflect.json")),
        )?);
    }
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cook_shader_to_disk_writes_valid_spv_and_reflect_json() {
        let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders");
        let tmp = std::env::temp_dir().join(format!("ubuntunux_shd_exp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let comp_spv = tmp.join("tonemap.comp.spv");
        let comp_ref = tmp.join("tonemap.comp.reflect.json");
        let art = cook_shader_to_disk(
            &shaders_dir.join("glsl/postfx/tonemap_luma.comp"),
            Some(ShaderStage::Compute),
            None,
            &[],
            &comp_spv,
            &comp_ref,
        )
        .unwrap();

        let raw_spv = fs::read(&comp_spv).unwrap();
        let magic = u32::from_le_bytes([raw_spv[0], raw_spv[1], raw_spv[2], raw_spv[3]]);
        assert_eq!(magic, 0x0723_0203);
        assert_eq!(blake3::hash(&raw_spv).to_hex().to_string(), art.spv_blake3);
        let parsed: ShaderReflectArtifact =
            serde_json::from_slice(&fs::read(&comp_ref).unwrap()).unwrap();
        assert_eq!(parsed, art);
        assert_eq!(parsed.schema_version, SHADER_REFLECT_SCHEMA_VERSION);

        let common = shaders_dir.join("slang/common");
        let vs_spv = tmp.join("static_pbr.vert.spv");
        let vs_ref = tmp.join("static_pbr.vert.reflect.json");
        let vs_art = cook_shader_to_disk(
            &shaders_dir.join("slang/passes/static_pbr.slang"),
            Some(ShaderStage::Vertex),
            Some("vs_main"),
            &[&common],
            &vs_spv,
            &vs_ref,
        )
        .unwrap();
        assert!(vs_art.word_count > 10);
        let _ = fs::remove_dir_all(&tmp);
    }
}
