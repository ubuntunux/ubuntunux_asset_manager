//! Deterministic cross-language golden fixture generator & verifier (`spec/golden_fixtures/`).

use anyhow::{Context, Result};
use core_schema::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetMetrics, CacheCompression,
    SignedAssetManifest, TextureCookFormat, TextureUsage,
};
use engine_pipeline::asset_db::{AssetSigningKeypair, sign_manifest};
use engine_pipeline::cook_shd::{ShaderReflectArtifact, ShaderStage, cook_shader_to_disk};
use engine_pipeline::cook_tex::cook_rgba8_to_dds;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const GOLDEN_SIGN_SEED_HEX: &str =
    "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";

/// Writes a byte-exact `UBPK` v1 archive matching `engine_runtime/src/vfs/pak_chunk.rs`.
fn build_ubpk_v1_uncompressed(
    signed: &SignedAssetManifest,
    blobs: &BTreeMap<String, Vec<u8>>,
) -> Result<Vec<u8>> {
    let manifest_bytes = serde_json::to_vec(signed)?;
    let mut records: Vec<(String, u64, u64, [u8; 32])> = Vec::new();
    let mut payload_blob = Vec::new();
    for path in signed.manifest.entries.keys() {
        let raw = blobs
            .get(path)
            .with_context(|| format!("missing golden blob for {path}"))?;
        let offset = payload_blob.len() as u64;
        let len = raw.len() as u64;
        let hash = *blake3::hash(raw).as_bytes();
        payload_blob.extend_from_slice(raw);
        records.push((path.clone(), offset, len, hash));
    }

    let mut pak = Vec::new();
    pak.extend_from_slice(b"UBPK");
    pak.extend_from_slice(&1u32.to_le_bytes());
    pak.extend_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    pak.extend_from_slice(&manifest_bytes);
    pak.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for (path, offset, len, hash) in &records {
        let pb = path.as_bytes();
        pak.extend_from_slice(&(pb.len() as u32).to_le_bytes());
        pak.extend_from_slice(pb);
        pak.extend_from_slice(&offset.to_le_bytes());
        pak.extend_from_slice(&len.to_le_bytes()); // compressed_len == uncompressed_len
        pak.extend_from_slice(&len.to_le_bytes());
        pak.push(CacheCompression::None.tag()); // 0 = uncompressed
        pak.extend_from_slice(hash);
    }
    pak.extend_from_slice(&payload_blob);
    Ok(pak)
}

pub fn generate_golden(spec_dir: &Path) -> Result<()> {
    let out_dir = spec_dir.join("golden_fixtures");
    fs::create_dir_all(&out_dir)?;
    let shaders_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders");
    let common_dir = shaders_dir.join("slang/common");

    // 1. Shaders: .spv + .reflect.json
    let comp_art = cook_shader_to_disk(
        &shaders_dir.join("glsl/postfx/tonemap_luma.comp"),
        Some(ShaderStage::Compute),
        None,
        &[],
        &out_dir.join("sample_tonemap.comp.spv"),
        &out_dir.join("sample_tonemap.comp.reflect.json"),
    )?;
    let vert_art = cook_shader_to_disk(
        &shaders_dir.join("slang/passes/static_pbr.slang"),
        Some(ShaderStage::Vertex),
        Some("vs_main"),
        &[&common_dir],
        &out_dir.join("sample_static_pbr.vert.spv"),
        &out_dir.join("sample_static_pbr.vert.reflect.json"),
    )?;

    // 2. Texture: 16x16 BC7 sRGB DDS + .tail.dds
    let mut rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16u32 {
        for x in 0..16u32 {
            let i = ((y * 16 + x) * 4) as usize;
            let checker = ((x / 4) + (y / 4)) % 2 == 0;
            rgba[i] = if checker { 210 } else { 80 };
            rgba[i + 1] = if checker { 170 } else { 95 };
            rgba[i + 2] = if checker { 64 } else { 120 };
            rgba[i + 3] = 255;
        }
    }
    let tex_rep = cook_rgba8_to_dds(
        &rgba,
        16,
        16,
        TextureUsage::Albedo,
        TextureCookFormat::Bc7,
        true,
        "golden_checker",
        &out_dir.join("sample_albedo.dds"),
    )?;

    // 3. HeightField: 4x4 grid with 1 cave hole at (3, 0)
    let heights = vec![
        0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0, 3.0, 4.0, 5.0, 6.0,
    ];
    let mut hole_mask = vec![false; 16];
    hole_mask[3] = true;
    let hfield = json!({
        "width": 4,
        "height": 4,
        "cell_size_m": 1.0,
        "origin_xz": [0.0, 0.0],
        "heights": heights,
        "hole_mask": hole_mask,
    });
    fs::write(
        out_dir.join("sample_terrain.hfield"),
        serde_json::to_string_pretty(&hfield)? + "\n",
    )?;

    // 4. Cross-language JSON domain samples (additive-safe, logical shader ID)
    let matinst = json!({
        "schema_version": 2,
        "shader": "passes/static_pbr",
        "material_name": "slang/passes/static_pbr",
        "material_parameters": { "textureBase": "sample_albedo.dds" }
    });
    let model = json!({
        "schema_version": 2,
        "name": "sample_prop",
        "mesh_path": "meshes/sample_prop.gltf",
        "material_slots": [{ "slot": "body", "material_path": "sample_prop.matinst" }],
        "colliders": [{ "shape": "capsule", "radius": 0.5, "height": 1.75, "layer": "default" }],
        "sockets": [{ "name": "hand_r_weapon", "bone": "hand_r", "offset": [0.0, 0.2, 0.4] }]
    });
    let scene = json!({
        "schema_version": 2,
        "scene_id": "sample_arena",
        "coord_space": "lh_yup",
        "hfield_path": "sample_terrain.hfield",
        "actors": [{ "id": "hero", "mesh_path": "meshes/sample_prop.gltf", "transform": [0.0, 0.0, -2.0] }],
        "lights": [{ "name": "sun", "kind": "directional", "color_rgb": [1.0, 0.9, 0.7], "intensity": 1.0, "direction": [0.4, 0.8, 0.4] }]
    });
    let matinst_bytes = serde_json::to_vec_pretty(&matinst)?;
    fs::write(out_dir.join("sample_prop.matinst"), &matinst_bytes)?;
    fs::write(
        out_dir.join("sample_prop.model"),
        serde_json::to_string_pretty(&model)? + "\n",
    )?;
    fs::write(
        out_dir.join("sample_arena.scene"),
        serde_json::to_string_pretty(&scene)? + "\n",
    )?;

    // 5. UBPK v1 golden archive (uncompressed so any language can verify raw payload bytes)
    let mut blobs = BTreeMap::new();
    let payload_a = b"{\"golden\":true,\"id\":\"sample_a\"}".to_vec();
    let payload_b = matinst_bytes;
    blobs.insert("data/sample_a.json".to_owned(), payload_a.clone());
    blobs.insert(
        "materials/sample_prop.matinst".to_owned(),
        payload_b.clone(),
    );

    let mut entries = BTreeMap::new();
    for (p, b) in &blobs {
        entries.insert(
            p.clone(),
            AssetManifestEntry {
                guid: core_ids::AssetGuid::from_logical_path(p),
                logical_path: p.clone(),
                kind: AssetKind::GameData,
                size_bytes: b.len() as u64,
                content_blake3: blake3::hash(b).to_hex().to_string(),
                dependencies: Vec::new(),
                tags: vec!["golden".to_owned()],
                chunks: Vec::new(),
                metrics: AssetMetrics::default(),
            },
        );
    }
    let manifest = AssetManifest {
        schema_version: 1,
        manifest_revision: 1,
        root_label: "golden".to_owned(),
        entries,
    };
    let kp = AssetSigningKeypair::from_seed_hex(GOLDEN_SIGN_SEED_HEX)?;
    let signed = sign_manifest(&manifest, &kp)?;
    let pak_bytes = build_ubpk_v1_uncompressed(&signed, &blobs)?;
    fs::write(out_dir.join("sample_pack.ubpk"), &pak_bytes)?;

    let expected = json!({
        "schema_version": 1,
        "coord_space": "lh_yup",
        "shaders": {
            "tonemap": {
                "spv_file": "sample_tonemap.comp.spv",
                "reflect_file": "sample_tonemap.comp.reflect.json",
                "word_count": comp_art.word_count,
                "spv_blake3": comp_art.spv_blake3,
                "descriptor_count": comp_art.reflection.descriptors.len(),
                "push_constant_bytes": comp_art.reflection.push_constant_bytes,
            },
            "static_pbr_vert": {
                "spv_file": "sample_static_pbr.vert.spv",
                "reflect_file": "sample_static_pbr.vert.reflect.json",
                "word_count": vert_art.word_count,
                "spv_blake3": vert_art.spv_blake3,
                "descriptor_count": vert_art.reflection.descriptors.len(),
                "push_constant_bytes": vert_art.reflection.push_constant_bytes,
            }
        },
        "dds": {
            "file": "sample_albedo.dds",
            "tail_file": "sample_albedo.tail.dds",
            "width": 16,
            "height": 16,
            "mip_levels": tex_rep.mip_levels,
            "dxgi_format_bc7_srgb": 99,
            "header_bytes": 148,
        },
        "hfield": {
            "file": "sample_terrain.hfield",
            "width": 4,
            "height": 4,
            "hole_count": 1,
            "sample_at_1_5_1_5": 3.0,
        },
        "ubpk": {
            "file": "sample_pack.ubpk",
            "version": 1,
            "entry_count": 2,
            "payload_a_path": "data/sample_a.json",
            "payload_a_len": payload_a.len(),
            "payload_a_blake3": blake3::hash(&payload_a).to_hex().to_string(),
            "size_bytes": pak_bytes.len(),
        }
    });
    fs::write(
        out_dir.join("expected_golden.json"),
        serde_json::to_string_pretty(&expected)? + "\n",
    )?;
    println!("{}", serde_json::to_string_pretty(&expected)?);
    Ok(())
}

pub fn verify_golden(spec_dir: &Path) -> Result<()> {
    let dir = spec_dir.join("golden_fixtures");
    let expected: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("expected_golden.json"))?)?;

    for key in ["tonemap", "static_pbr_vert"] {
        let e = &expected["shaders"][key];
        let spv_bytes = fs::read(dir.join(e["spv_file"].as_str().unwrap()))?;
        let magic = u32::from_le_bytes([spv_bytes[0], spv_bytes[1], spv_bytes[2], spv_bytes[3]]);
        anyhow::ensure!(magic == 0x0723_0203, "{key}: invalid SPIR-V magic");
        let art: ShaderReflectArtifact =
            serde_json::from_slice(&fs::read(dir.join(e["reflect_file"].as_str().unwrap()))?)?;
        anyhow::ensure!(art.spv_blake3 == blake3::hash(&spv_bytes).to_hex().to_string());
        anyhow::ensure!(art.word_count == e["word_count"].as_u64().unwrap() as usize);
    }

    let dds = fs::read(dir.join(expected["dds"]["file"].as_str().unwrap()))?;
    anyhow::ensure!(&dds[0..4] == b"DDS ", "invalid DDS magic");
    let dxgi = u32::from_le_bytes([dds[128], dds[129], dds[130], dds[131]]);
    anyhow::ensure!(dxgi == expected["dds"]["dxgi_format_bc7_srgb"].as_u64().unwrap() as u32);

    let pak = fs::read(dir.join(expected["ubpk"]["file"].as_str().unwrap()))?;
    anyhow::ensure!(&pak[0..4] == b"UBPK", "invalid UBPK magic");
    let ver = u32::from_le_bytes([pak[4], pak[5], pak[6], pak[7]]);
    anyhow::ensure!(ver == 1, "expected UBPK v1");
    anyhow::ensure!(pak.len() == expected["ubpk"]["size_bytes"].as_u64().unwrap() as usize);

    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({ "verified": true, "dir": dir.display().to_string() })
        )?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ubpk_v1_header_layout_matches_runtime_spec() {
        let mut blobs = BTreeMap::new();
        blobs.insert("a.json".to_owned(), b"{}".to_vec());
        let mut entries = BTreeMap::new();
        entries.insert(
            "a.json".to_owned(),
            AssetManifestEntry {
                guid: core_ids::AssetGuid::from_logical_path("a.json"),
                logical_path: "a.json".to_owned(),
                kind: AssetKind::GameData,
                size_bytes: 2,
                content_blake3: blake3::hash(b"{}").to_hex().to_string(),
                dependencies: Vec::new(),
                tags: Vec::new(),
                chunks: Vec::new(),
                metrics: AssetMetrics::default(),
            },
        );
        let manifest = AssetManifest {
            schema_version: 1,
            manifest_revision: 1,
            root_label: "t".to_owned(),
            entries,
        };
        let kp = AssetSigningKeypair::from_seed_hex(GOLDEN_SIGN_SEED_HEX).unwrap();
        let signed = sign_manifest(&manifest, &kp).unwrap();
        let pak = build_ubpk_v1_uncompressed(&signed, &blobs).unwrap();
        assert_eq!(&pak[0..4], b"UBPK");
        assert_eq!(u32::from_le_bytes([pak[4], pak[5], pak[6], pak[7]]), 1);
        let m_len = u64::from_le_bytes(pak[8..16].try_into().unwrap()) as usize;
        let rec_count = u32::from_le_bytes(pak[16 + m_len..20 + m_len].try_into().unwrap());
        assert_eq!(rec_count, 1);
    }
}
