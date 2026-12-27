use crate::cook_shd::ShaderCookError;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pinned Slang compiler release version expected in Phase 0-B (`ADR-002`).
pub const PINNED_SLANG_VERSION: &str = "2026.24.2";

/// Discovered shader toolchain executables and version strings.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ShaderToolchainStatus {
    pub slangc_path: String,
    pub slangc_version: String,
    pub pinned_slang_version: String,
    pub glslang_path: String,
    pub glslang_version: String,
}

fn find_executable_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn resolve_slangc_path() -> Result<PathBuf, ShaderCookError> {
    if let Ok(explicit) = env::var("SLANGC") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Some(in_path) = find_executable_in_path("slangc") {
        return Ok(in_path);
    }
    if let Ok(home) = env::var("HOME") {
        let home_dir = PathBuf::from(home);
        let candidates = [
            home_dir.join(".local/bin/slangc"),
            home_dir
                .join(".local/share/slang")
                .join(format!("v{PINNED_SLANG_VERSION}"))
                .join("bin/slangc"),
        ];
        for candidate in candidates {
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err(ShaderCookError::ToolchainMissing {
        tool: "slangc",
        hint: format!(
            "set SLANGC env var or install slangc v{PINNED_SLANG_VERSION} to ~/.local/bin/slangc"
        ),
    })
}

fn resolve_glslang_path() -> Result<PathBuf, ShaderCookError> {
    if let Ok(explicit) = env::var("GLSLANG_VALIDATOR") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Some(in_path) = find_executable_in_path("glslangValidator") {
        return Ok(in_path);
    }
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let candidate = Path::new(&sdk).join("bin/glslangValidator");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(ShaderCookError::ToolchainMissing {
        tool: "glslangValidator",
        hint: "set GLSLANG_VALIDATOR or VULKAN_SDK environment variable".to_owned(),
    })
}

fn query_version(exe: &Path, arg: &str) -> Result<String, ShaderCookError> {
    let output = Command::new(exe)
        .arg(arg)
        .output()
        .map_err(|err| ShaderCookError::Io {
            path: exe.display().to_string(),
            detail: err.to_string(),
        })?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    let text = if !stdout.is_empty() { stdout } else { stderr };
    if text.is_empty() && !output.status.success() {
        return Err(ShaderCookError::CompileFailed {
            path: exe.display().to_string(),
            stderr: format!("version probe exited with {}", output.status),
        });
    }
    Ok(text.lines().next().unwrap_or("unknown").trim().to_owned())
}

pub(crate) fn slangc_binary() -> Result<PathBuf, ShaderCookError> {
    resolve_slangc_path()
}

pub(crate) fn glslang_binary() -> Result<PathBuf, ShaderCookError> {
    resolve_glslang_path()
}

/// Probes both `slangc` and `glslangValidator` installations and reports their versions.
pub fn probe_shader_toolchain() -> Result<ShaderToolchainStatus, ShaderCookError> {
    let slangc = resolve_slangc_path()?;
    let glslang = resolve_glslang_path()?;
    let slangc_version = query_version(&slangc, "-v")?;
    let glslang_version = query_version(&glslang, "--version")?;
    Ok(ShaderToolchainStatus {
        slangc_path: slangc.display().to_string(),
        slangc_version,
        pinned_slang_version: PINNED_SLANG_VERSION.to_owned(),
        glslang_path: glslang.display().to_string(),
        glslang_version,
    })
}
