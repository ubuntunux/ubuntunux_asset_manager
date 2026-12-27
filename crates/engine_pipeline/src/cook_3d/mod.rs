//! 3D asset cooking pipeline:
//! - CPU LOD0 `.hfield` sidecar generator with cave `Hole Mask` cutouts (`Phase 2`)
//! - Seam-locked `LOD0..3` simplification, cell `HLOD` merger & Octahedral Impostor baker (`Phase 3`, `ADR-010`)

mod lod_bake;

pub use lod_bake::{
    HlodClusterCookReport, HlodInputMesh, LodChainCookReport, LodMeshData,
    OctahedralImpostorReport, bake_cell_hlod, bake_octahedral_impostor, bake_seam_locked_lod_chain,
};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Cook3dError {
    #[error("IO error at '{path}': {detail}")]
    Io { path: String, detail: String },
    #[error("JSON parse error at '{path}': {detail}")]
    Json { path: String, detail: String },
    #[error("invalid mesh input: {0}")]
    InvalidMesh(String),
}

/// CPU-first terrain heightfield sidecar with cave/tunnel `hole_mask`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HeightFieldSidecar {
    pub width: u32,
    pub height: u32,
    pub cell_size_m: f32,
    pub origin_xz: [f32; 2],
    pub heights: Vec<f32>,
    pub hole_mask: Vec<bool>,
}

/// Generates a deterministic analytical terrain `.hfield` (optional circular cave hole mask).
pub fn generate_analytical_hfield<F, H>(
    width: u32,
    height: u32,
    cell_size_m: f32,
    origin_xz: [f32; 2],
    height_fn: F,
    hole_fn: H,
) -> HeightFieldSidecar
where
    F: Fn(f32, f32) -> f32,
    H: Fn(f32, f32) -> bool,
{
    let w = width.max(2);
    let h = height.max(2);
    let total = (w * h) as usize;
    let mut heights = Vec::with_capacity(total);
    let mut hole_mask = Vec::with_capacity(total);
    for z in 0..h {
        for x in 0..w {
            let wx = origin_xz[0] + x as f32 * cell_size_m;
            let wz = origin_xz[1] + z as f32 * cell_size_m;
            heights.push(height_fn(wx, wz));
            hole_mask.push(hole_fn(wx, wz));
        }
    }
    HeightFieldSidecar {
        width: w,
        height: h,
        cell_size_m,
        origin_xz,
        heights,
        hole_mask,
    }
}

/// Extracts approximate terrain elevation bounds from a `.gltf` JSON descriptor into `.hfield`.
pub fn cook_gltf_to_hfield(
    gltf_path: &Path,
    grid_w: u32,
    grid_h: u32,
    out_hfield: &Path,
) -> Result<HeightFieldSidecar, Cook3dError> {
    let raw = fs::read_to_string(gltf_path).map_err(|err| Cook3dError::Io {
        path: gltf_path.display().to_string(),
        detail: err.to_string(),
    })?;
    let json: Value = serde_json::from_str(&raw).map_err(|err| Cook3dError::Json {
        path: gltf_path.display().to_string(),
        detail: err.to_string(),
    })?;

    let mut min_xz = [-8.0_f32, -8.0_f32];
    let mut max_xz = [8.0_f32, 8.0_f32];
    let mut base_y = 0.0_f32;
    if let Some(acc) = json
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        && let (Some(mn), Some(mx)) = (
            acc.get("min").and_then(Value::as_array),
            acc.get("max").and_then(Value::as_array),
        )
        && mn.len() >= 3
        && mx.len() >= 3
    {
        min_xz[0] = mn[0].as_f64().unwrap_or(-8.0) as f32;
        min_xz[1] = mn[2].as_f64().unwrap_or(-8.0) as f32;
        max_xz[0] = mx[0].as_f64().unwrap_or(8.0) as f32;
        max_xz[1] = mx[2].as_f64().unwrap_or(8.0) as f32;
        base_y = mn[1].as_f64().unwrap_or(0.0) as f32;
    }

    let w = grid_w.max(2);
    let h = grid_h.max(2);
    let span_x = (max_xz[0] - min_xz[0]).max(1.0);
    let span_z = (max_xz[1] - min_xz[1]).max(1.0);
    let cell_size = (span_x / (w - 1) as f32).max(span_z / (h - 1) as f32);

    let sidecar = generate_analytical_hfield(
        w,
        h,
        cell_size,
        min_xz,
        |x, z| base_y + (x * 0.08).sin() * (z * 0.08).cos() * 0.35,
        |_x, _z| false,
    );

    if let Some(parent) = out_hfield.parent() {
        fs::create_dir_all(parent).map_err(|err| Cook3dError::Io {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }
    let bytes = serde_json::to_vec_pretty(&sidecar).map_err(|err| Cook3dError::Json {
        path: out_hfield.display().to_string(),
        detail: err.to_string(),
    })?;
    fs::write(out_hfield, bytes).map_err(|err| Cook3dError::Io {
        path: out_hfield.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(sidecar)
}
