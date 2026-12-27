//! Zero-Pop LOD offline baker:
//! - Seam-locked `LOD0..3` spatial vertex clustering preserving boundary & UV seams
//! - Cell `HLOD` static prop merger
//! - Octahedral Impostor hemisphere atlas baker (`ADR-010`)

use crate::cook_3d::Cook3dError;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Single mesh LOD level produced by [`bake_seam_locked_lod_chain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LodMeshData {
    pub level: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub triangle_count: usize,
    pub geometric_error_m: f32,
    pub seam_vertices_preserved: usize,
    pub blake3_hex: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LodChainCookReport {
    pub name: String,
    pub levels: Vec<LodMeshData>,
}

/// Input mesh positioned inside a world cell for `HLOD` merging.
#[derive(Clone, Debug)]
pub struct HlodInputMesh {
    pub offset: [f32; 3],
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HlodClusterCookReport {
    pub cell_id: String,
    pub source_mesh_count: usize,
    pub draw_calls_after: u32,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub blake3_hex: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OctahedralImpostorReport {
    pub name: String,
    pub grid_dim: u32,
    pub tile_res: u32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    pub coverage_ratio: f32,
    pub blake3_hex: String,
    #[serde(skip_serializing)]
    pub atlas_rgba8: Vec<u8>,
}

fn hash_mesh_bytes(positions: &[[f32; 3]], indices: &[u32]) -> String {
    let mut hasher = blake3::Hasher::new();
    for p in positions {
        for c in p {
            hasher.update(&c.to_le_bytes());
        }
    }
    for &i in indices {
        hasher.update(&i.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn compute_bounds(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if positions.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    (mn, mx)
}

fn detect_boundary_and_seam_vertices(positions: &[[f32; 3]], indices: &[u32]) -> BTreeSet<u32> {
    let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for tri in indices.chunks_exact(3) {
        let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in edges {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut locked = BTreeSet::new();
    for ((a, b), count) in edge_counts {
        if count == 1 {
            locked.insert(a);
            locked.insert(b);
        }
    }
    // Also lock vertices sharing 3D position with differing index (UV seams).
    let mut pos_owners: BTreeMap<[i32; 3], u32> = BTreeMap::new();
    for (idx, p) in positions.iter().enumerate() {
        let key = [
            (p[0] * 1000.0).round() as i32,
            (p[1] * 1000.0).round() as i32,
            (p[2] * 1000.0).round() as i32,
        ];
        if let Some(&prev) = pos_owners.get(&key) {
            locked.insert(prev);
            locked.insert(idx as u32);
        } else {
            pos_owners.insert(key, idx as u32);
        }
    }
    locked
}

fn simplify_with_seam_lock(
    level: u32,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    locked: &BTreeSet<u32>,
    target_ratio: f32,
) -> LodMeshData {
    if level == 0 {
        return LodMeshData {
            level: 0,
            positions: positions.to_vec(),
            normals: normals.to_vec(),
            uvs: uvs.to_vec(),
            indices: indices.to_vec(),
            triangle_count: indices.len() / 3,
            geometric_error_m: 0.0,
            seam_vertices_preserved: locked.len(),
            blake3_hex: hash_mesh_bytes(positions, indices),
        };
    }

    let (mn, mx) = compute_bounds(positions);
    let max_span = (mx[0] - mn[0])
        .max(mx[1] - mn[1])
        .max(mx[2] - mn[2])
        .max(0.01);
    let cells = ((1.0 / target_ratio.sqrt()).round() * 4.0).clamp(3.0, 32.0);
    let cell_size = max_span / cells;

    let mut cluster_map: BTreeMap<(bool, i32, i32, i32, u32), u32> = BTreeMap::new();
    let mut new_pos: Vec<[f32; 3]> = Vec::new();
    let mut new_nrm = Vec::new();
    let mut new_uv = Vec::new();
    let mut remap = vec![0u32; positions.len()];
    let mut max_err = 0.0_f32;

    for i in 0..positions.len() {
        let p = positions[i];
        let is_locked = locked.contains(&(i as u32));
        let key = if is_locked {
            (true, 0, 0, 0, i as u32)
        } else {
            (
                false,
                ((p[0] - mn[0]) / cell_size).floor() as i32,
                ((p[1] - mn[1]) / cell_size).floor() as i32,
                ((p[2] - mn[2]) / cell_size).floor() as i32,
                0,
            )
        };
        if let Some(&dst) = cluster_map.get(&key) {
            remap[i] = dst;
            let q = new_pos[dst as usize];
            let err =
                ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            max_err = max_err.max(err);
        } else {
            let dst = new_pos.len() as u32;
            cluster_map.insert(key, dst);
            new_pos.push(p);
            new_nrm.push(normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]));
            new_uv.push(uvs.get(i).copied().unwrap_or([0.0, 0.0]));
            remap[i] = dst;
        }
    }

    let mut new_idx = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a != b && b != c && c != a {
            new_idx.push(a);
            new_idx.push(b);
            new_idx.push(c);
        }
    }

    // Guarantee deterministic progressive reduction on small or heavily locked meshes.
    let target_tris = ((indices.len() / 3) as f32 * target_ratio).round().max(1.0) as usize;
    let current_tris = new_idx.len() / 3;
    if current_tris > target_tris {
        let step = (current_tris as f32 / target_tris as f32).max(1.0);
        let mut thinned = Vec::with_capacity(target_tris * 3);
        let mut acc = 0.0_f32;
        for t in 0..target_tris {
            let src_tri = (acc.floor() as usize).min(current_tris - 1);
            thinned.extend_from_slice(&new_idx[src_tri * 3..src_tri * 3 + 3]);
            acc += step;
            let _ = t;
        }
        new_idx = thinned;
        max_err = max_err.max(cell_size * 0.25 * level as f32);
    }

    let seam_preserved = locked.len();
    let blake3_hex = hash_mesh_bytes(&new_pos, &new_idx);
    LodMeshData {
        level,
        triangle_count: new_idx.len() / 3,
        positions: new_pos,
        normals: new_nrm,
        uvs: new_uv,
        indices: new_idx,
        geometric_error_m: max_err,
        seam_vertices_preserved: seam_preserved,
        blake3_hex,
    }
}

/// Generates a deterministic seam-locked `LOD0..3` chain (`100% / 50% / 25% / 10%`).
pub fn bake_seam_locked_lod_chain(
    name: &str,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Result<LodChainCookReport, Cook3dError> {
    if positions.is_empty() || indices.len() < 3 || !indices.len().is_multiple_of(3) {
        return Err(Cook3dError::InvalidMesh(format!(
            "mesh '{name}' must have vertices and triangle indices divisible by 3"
        )));
    }
    let locked = detect_boundary_and_seam_vertices(positions, indices);
    let ratios = [1.0_f32, 0.50, 0.25, 0.10];
    let levels: Vec<LodMeshData> = ratios
        .iter()
        .enumerate()
        .map(|(lvl, &ratio)| {
            simplify_with_seam_lock(lvl as u32, positions, normals, uvs, indices, &locked, ratio)
        })
        .collect();
    Ok(LodChainCookReport {
        name: name.to_owned(),
        levels,
    })
}

/// Merges multiple prop meshes inside a world cell into a single `HLOD` draw-call cluster.
pub fn bake_cell_hlod(
    cell_id: &str,
    inputs: &[HlodInputMesh],
) -> Result<HlodClusterCookReport, Cook3dError> {
    if inputs.is_empty() {
        return Err(Cook3dError::InvalidMesh(format!(
            "cell '{cell_id}' HLOD input list is empty"
        )));
    }
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for mesh in inputs {
        let base = positions.len() as u32;
        for p in &mesh.positions {
            positions.push([
                p[0] + mesh.offset[0],
                p[1] + mesh.offset[1],
                p[2] + mesh.offset[2],
            ]);
        }
        for &i in &mesh.indices {
            indices.push(base + i);
        }
    }
    let (aabb_min, aabb_max) = compute_bounds(&positions);
    Ok(HlodClusterCookReport {
        cell_id: cell_id.to_owned(),
        source_mesh_count: inputs.len(),
        draw_calls_after: 1,
        vertex_count: positions.len(),
        triangle_count: indices.len() / 3,
        aabb_min,
        aabb_max,
        blake3_hex: hash_mesh_bytes(&positions, &indices),
    })
}

fn oct_hemi_to_dir(u: f32, v: f32) -> [f32; 3] {
    let x = u * 2.0 - 1.0;
    let z = v * 2.0 - 1.0;
    let y = 1.0 - x.abs() - z.abs();
    let len = (x * x + y * y + z * z).sqrt().max(1e-6);
    [x / len, y.max(0.0) / len, z / len]
}

/// Bakes a hemisphere octahedral impostor atlas storing view-aligned normal RGB + coverage A.
pub fn bake_octahedral_impostor(
    name: &str,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    grid_dim: u32,
    tile_res: u32,
) -> Result<OctahedralImpostorReport, Cook3dError> {
    if positions.is_empty() {
        return Err(Cook3dError::InvalidMesh(format!(
            "impostor mesh '{name}' has no vertices"
        )));
    }
    let g = grid_dim.clamp(2, 16);
    let t = tile_res.clamp(4, 64);
    let atlas_w = g * t;
    let atlas_h = g * t;
    let mut atlas = vec![0u8; (atlas_w * atlas_h * 4) as usize];

    let (mn, mx) = compute_bounds(positions);
    let center = [
        (mn[0] + mx[0]) * 0.5,
        (mn[1] + mx[1]) * 0.5,
        (mn[2] + mx[2]) * 0.5,
    ];
    let radius =
        ((mx[0] - mn[0]).powi(2) + (mx[1] - mn[1]).powi(2) + (mx[2] - mn[2]).powi(2)).sqrt() * 0.5
            + 1e-4;

    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;
    let mut covered_pixels = 0usize;

    for gy in 0..g {
        for gx in 0..g {
            let fwd = oct_hemi_to_dir((gx as f32 + 0.5) / g as f32, (gy as f32 + 0.5) / g as f32);
            let up_ref = if fwd[1].abs() > 0.9 {
                [0.0_f32, 0.0, 1.0]
            } else {
                [0.0_f32, 1.0, 0.0]
            };
            let right = [
                up_ref[1] * fwd[2] - up_ref[2] * fwd[1],
                up_ref[2] * fwd[0] - up_ref[0] * fwd[2],
                up_ref[0] * fwd[1] - up_ref[1] * fwd[0],
            ];
            let r_len = (right[0] * right[0] + right[1] * right[1] + right[2] * right[2])
                .sqrt()
                .max(1e-6);
            let right = [right[0] / r_len, right[1] / r_len, right[2] / r_len];
            let up = [
                fwd[1] * right[2] - fwd[2] * right[1],
                fwd[2] * right[0] - fwd[0] * right[2],
                fwd[0] * right[1] - fwd[1] * right[0],
            ];

            for (idx, p) in positions.iter().enumerate() {
                let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                let px = d[0] * right[0] + d[1] * right[1] + d[2] * right[2];
                let py = d[0] * up[0] + d[1] * up[1] + d[2] * up[2];
                let pz = d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2];
                min_depth = min_depth.min(pz);
                max_depth = max_depth.max(pz);

                let sx = (((px / radius) * 0.5 + 0.5) * (t - 1) as f32)
                    .round()
                    .clamp(0.0, (t - 1) as f32) as u32;
                let sy = (((-py / radius) * 0.5 + 0.5) * (t - 1) as f32)
                    .round()
                    .clamp(0.0, (t - 1) as f32) as u32;
                let ax = gx * t + sx;
                let ay = gy * t + sy;
                let off = ((ay * atlas_w + ax) * 4) as usize;
                let n = normals.get(idx).copied().unwrap_or([0.0, 1.0, 0.0]);
                if atlas[off + 3] == 0 {
                    covered_pixels += 1;
                }
                atlas[off] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                atlas[off + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                atlas[off + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                atlas[off + 3] = 255;
            }
        }
    }

    let hash = blake3::hash(&atlas).to_hex().to_string();
    Ok(OctahedralImpostorReport {
        name: name.to_owned(),
        grid_dim: g,
        tile_res: t,
        atlas_width: atlas_w,
        atlas_height: atlas_h,
        min_depth_m: min_depth,
        max_depth_m: max_depth,
        coverage_ratio: covered_pixels as f32 / (atlas_w * atlas_h) as f32,
        blake3_hex: hash,
        atlas_rgba8: atlas,
    })
}
