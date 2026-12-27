use core_schema::{AssetKind, AssetMetrics, normalize_logical_path};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

pub(crate) fn extract_metadata_and_deps(
    logical_path: &str,
    abs_path: &Path,
    kind: AssetKind,
) -> (AssetMetrics, Vec<String>) {
    let ext = logical_path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut metrics = AssetMetrics::default();
    let mut deps = Vec::new();

    match kind {
        AssetKind::Texture if ext == "dds" => {
            parse_dds_header(abs_path, &mut metrics);
        }
        AssetKind::Mesh if ext == "gltf" => {
            if let Ok(raw) = fs::read(abs_path)
                && let Ok(json) = serde_json::from_slice::<Value>(&raw)
            {
                parse_gltf_metadata(logical_path, &json, &mut metrics, &mut deps);
            }
        }
        AssetKind::Model if ext == "model" => {
            if let Ok(raw) = fs::read(abs_path)
                && let Ok(json) = serde_json::from_slice::<Value>(&raw)
            {
                parse_model_metadata(&json, &mut metrics, &mut deps);
            }
        }
        AssetKind::MaterialInstance if ext == "matinst" => {
            if let Ok(raw) = fs::read(abs_path)
                && let Ok(json) = serde_json::from_slice::<Value>(&raw)
            {
                parse_matinst_deps(&json, &mut deps);
            }
        }
        AssetKind::Scene if ext == "scene" => {
            if let Ok(raw) = fs::read(abs_path)
                && let Ok(json) = serde_json::from_slice::<Value>(&raw)
            {
                parse_scene_deps(&json, &mut deps);
            }
        }
        AssetKind::GameData if ext == "data" || ext == "json" => {
            if let Ok(raw) = fs::read(abs_path)
                && let Ok(json) = serde_json::from_slice::<Value>(&raw)
            {
                parse_data_deps(&json, &mut deps);
            }
        }
        _ => {}
    }

    let mut clean: BTreeSet<String> = BTreeSet::new();
    for dep in deps {
        if let Ok(norm) = normalize_logical_path(&dep) {
            clean.insert(norm);
        }
    }
    (metrics, clean.into_iter().collect())
}

pub(crate) fn resolve_dependency_alias(dep: &str, existing: &BTreeSet<String>) -> String {
    if existing.contains(dep) {
        return dep.to_owned();
    }
    if let Some(stem) = dep.strip_suffix(".dds") {
        let png = format!("{stem}.png");
        if existing.contains(&png) {
            return png;
        }
    }
    if let Some(stem) = dep.strip_suffix(".gltf") {
        let glb = format!("{stem}.glb");
        if existing.contains(&glb) {
            return glb;
        }
    }
    dep.to_owned()
}

fn parse_dds_header(path: &Path, metrics: &mut AssetMetrics) {
    let Ok(mut file) = File::open(path) else {
        return;
    };
    let mut header = [0u8; 148];
    let Ok(n) = file.read(&mut header) else {
        return;
    };
    if n < 128 || &header[0..4] != b"DDS " {
        return;
    }
    let height = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let width = u32::from_le_bytes([header[16], header[17], header[18], header[19]]);
    let raw_mips = u32::from_le_bytes([header[28], header[29], header[30], header[31]]);
    let mips = raw_mips.max(1);
    let pf_flags = u32::from_le_bytes([header[80], header[81], header[82], header[83]]);
    let fourcc = &header[84..88];
    let bit_count = u32::from_le_bytes([header[88], header[89], header[90], header[91]]);

    let block_bytes: Option<u64> = if pf_flags & 0x04 != 0 {
        match fourcc {
            b"DXT1" | b"ATI1" | b"BC4U" | b"BC4S" => Some(8),
            b"DXT3" | b"DXT5" | b"ATI2" | b"BC5U" | b"BC5S" => Some(16),
            b"DX10" if n >= 148 => {
                let dxgi = u32::from_le_bytes([header[128], header[129], header[130], header[131]]);
                match dxgi {
                    70..=72 | 79..=81 => Some(8),            // BC1 / BC4
                    73..=78 | 82..=84 | 94..=99 => Some(16), // BC2 / BC3 / BC5 / BC6H / BC7
                    _ => None,
                }
            }
            _ => None,
        }
    } else {
        None
    };

    let mut total_vram = 0u64;
    let mut w = width.max(1);
    let mut h = height.max(1);
    for _ in 0..mips {
        let level_bytes = if let Some(bpb) = block_bytes {
            let bw = (w as u64).div_ceil(4);
            let bh = (h as u64).div_ceil(4);
            bw * bh * bpb
        } else {
            let bpp = u64::from(bit_count.max(32)).div_ceil(8);
            u64::from(w) * u64::from(h) * bpp
        };
        total_vram = total_vram.saturating_add(level_bytes);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }

    metrics.texture_width = Some(width);
    metrics.texture_height = Some(height);
    metrics.mip_count = Some(mips);
    metrics.vram_bytes = total_vram;
}

fn parse_gltf_metadata(
    logical_path: &str,
    json: &Value,
    metrics: &mut AssetMetrics,
    deps: &mut Vec<String>,
) {
    let accessors = json.get("accessors").and_then(Value::as_array);
    let mut total_verts = 0u64;
    let mut total_tris = 0u64;
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];

    if let Some(meshes) = json.get("meshes").and_then(Value::as_array) {
        for mesh in meshes {
            let Some(prims) = mesh.get("primitives").and_then(Value::as_array) else {
                continue;
            };
            for prim in prims {
                if let Some(pos_idx) = prim
                    .get("attributes")
                    .and_then(|a| a.get("POSITION"))
                    .and_then(Value::as_u64)
                    && let Some(acc) = accessors.and_then(|list| list.get(pos_idx as usize))
                {
                    total_verts += acc.get("count").and_then(Value::as_u64).unwrap_or(0);
                    expand_bounds(acc.get("min"), &mut min_v, &mut max_v);
                    expand_bounds(acc.get("max"), &mut min_v, &mut max_v);
                }
                if let Some(idx) = prim.get("indices").and_then(Value::as_u64)
                    && let Some(acc) = accessors.and_then(|list| list.get(idx as usize))
                {
                    total_tris += acc.get("count").and_then(Value::as_u64).unwrap_or(0) / 3;
                }
            }
        }
    }

    if total_verts > 0 {
        metrics.vertex_count = Some(total_verts);
    }
    if total_tris > 0 {
        metrics.triangle_count = Some(total_tris);
    }
    if min_v[0].is_finite() && max_v[0].is_finite() {
        metrics.dimensions_m = Some([
            (max_v[0] - min_v[0]).max(0.0),
            (max_v[1] - min_v[1]).max(0.0),
            (max_v[2] - min_v[2]).max(0.0),
        ]);
    }

    let bones: u32 = json
        .get("skins")
        .and_then(Value::as_array)
        .map(|skins| {
            skins
                .iter()
                .filter_map(|s| s.get("joints").and_then(Value::as_array))
                .map(|j| j.len() as u32)
                .sum()
        })
        .unwrap_or(0);
    if bones > 0 {
        metrics.bone_count = Some(bones);
    }

    let parent = logical_path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    for key in ["buffers", "images"] {
        if let Some(items) = json.get(key).and_then(Value::as_array) {
            for item in items {
                if let Some(uri) = item.get("uri").and_then(Value::as_str)
                    && !uri.starts_with("data:")
                {
                    let joined = if parent.is_empty() {
                        uri.to_owned()
                    } else {
                        format!("{parent}/{uri}")
                    };
                    deps.push(joined);
                }
            }
        }
    }
}

fn expand_bounds(val: Option<&Value>, min_v: &mut [f32; 3], max_v: &mut [f32; 3]) {
    let Some(arr) = val.and_then(Value::as_array) else {
        return;
    };
    if arr.len() < 3 {
        return;
    }
    for i in 0..3 {
        if let Some(x) = arr[i].as_f64() {
            let xf = x as f32;
            min_v[i] = min_v[i].min(xf);
            max_v[i] = max_v[i].max(xf);
        }
    }
}

fn parse_model_metadata(json: &Value, metrics: &mut AssetMetrics, deps: &mut Vec<String>) {
    if let (Some(min_a), Some(max_a)) = (
        json.get("_bounding_box")
            .and_then(|b| b.get("_min"))
            .and_then(Value::as_array),
        json.get("_bounding_box")
            .and_then(|b| b.get("_max"))
            .and_then(Value::as_array),
    ) && min_a.len() >= 3
        && max_a.len() >= 3
    {
        let dim = |i: usize| {
            let lo = min_a[i].as_f64().unwrap_or(0.0) as f32;
            let hi = max_a[i].as_f64().unwrap_or(0.0) as f32;
            (hi - lo).abs()
        };
        metrics.dimensions_m = Some([dim(0), dim(1), dim(2)]);
    }

    if let Some(ctype) = json
        .get("_collision")
        .and_then(|c| c.get("_collision_type"))
        .and_then(Value::as_str)
    {
        metrics.has_collision = ctype != "NONE" && !ctype.is_empty();
        metrics.collision_type = Some(ctype.to_owned());
    }

    if let Some(mesh) = json.get("_mesh").and_then(Value::as_str)
        && !mesh.is_empty()
    {
        deps.push(with_prefix_and_ext(mesh, "meshes", "gltf"));
    }
    if let Some(mats) = json.get("_material_instances").and_then(Value::as_array) {
        for mat in mats {
            if let Some(name) = mat.as_str()
                && !name.is_empty()
            {
                deps.push(with_prefix_and_ext(name, "material_instances", "matinst"));
            }
        }
    }
}

fn parse_matinst_deps(json: &Value, deps: &mut Vec<String>) {
    if let Some(params) = json.get("material_parameters").and_then(Value::as_object) {
        for (key, val) in params {
            if let Some(tex) = val.as_str()
                && !tex.is_empty()
                && (key.to_ascii_lowercase().contains("texture") || tex.contains('/'))
            {
                deps.push(with_prefix_and_ext(tex, "textures", "dds"));
            }
        }
    }
    collect_path_fields(json, deps);
}

fn parse_scene_deps(json: &Value, deps: &mut Vec<String>) {
    for section in ["_static_objects", "_skeletal_objects"] {
        if let Some(map) = json.get(section).and_then(Value::as_object) {
            for obj in map.values() {
                if let Some(model_name) = obj.get("_model_data_name").and_then(Value::as_str)
                    && !model_name.is_empty()
                {
                    deps.push(with_prefix_and_ext(model_name, "models", "model"));
                }
            }
        }
    }
    collect_path_fields(json, deps);
}

fn parse_data_deps(json: &Value, deps: &mut Vec<String>) {
    if let Some(base) = json.get("_base_profile").and_then(Value::as_str)
        && !base.is_empty()
    {
        deps.push(with_prefix_and_ext(base, "game_data", "data"));
    }
    collect_path_fields(json, deps);
}

fn looks_like_asset_path(s: &str) -> bool {
    if s.contains('/') {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    [
        ".gltf", ".glb", ".dds", ".png", ".matinst", ".scene", ".model", ".bank", ".ogg", ".wav",
        ".data",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

fn collect_path_fields(value: &Value, deps: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                    && ((k.ends_with("_path") && looks_like_asset_path(s))
                        || (matches!(
                            k.as_str(),
                            "mesh" | "material" | "scene" | "texture" | "audio_bank"
                        ) && looks_like_asset_path(s)))
                {
                    deps.push(s.to_owned());
                } else {
                    collect_path_fields(v, deps);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_path_fields(item, deps);
            }
        }
        _ => {}
    }
}

fn with_prefix_and_ext(raw: &str, prefix: &str, ext: &str) -> String {
    let clean = raw.replace('\\', "/");
    let clean = clean.trim_start_matches("./").trim_start_matches('/');
    let with_prefix = if clean.starts_with(&format!("{prefix}/")) || clean.starts_with("assets/") {
        clean.to_owned()
    } else {
        format!("{prefix}/{clean}")
    };
    let has_ext = with_prefix
        .rsplit('/')
        .next()
        .map(|name| name.contains('.'))
        .unwrap_or(false);
    if has_ext {
        with_prefix
    } else {
        format!("{with_prefix}.{ext}")
    }
}
