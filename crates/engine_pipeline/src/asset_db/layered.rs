use super::AssetDbError;
use super::metadata::resolve_dependency_alias;
use super::scanner::{ScanConfig, scan_directory};
use core_ids::AssetGuid;
use core_schema::{AssetManifest, ResolvedLayerMount};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Inputs describing a priority-ordered layered asset scan (`ADR-012`).
#[derive(Clone, Debug)]
pub struct LayeredScanRequest<'a> {
    pub mounts: &'a [ResolvedLayerMount],
    pub known_prefixes: BTreeSet<String>,
    pub allowed_overrides: BTreeSet<String>,
}

/// Records a logical path defined by more than one layer in the stack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AssetOverride {
    pub logical_path: String,
    pub winner_layer: String,
    pub shadowed_layers: Vec<String>,
    pub allowed: bool,
}

/// Merged manifest and override diagnostics produced by [`scan_layered_mounts`].
#[derive(Clone, Debug, Serialize)]
pub struct LayeredScanReport {
    pub manifest: AssetManifest,
    pub overrides: Vec<AssetOverride>,
    pub layer_entry_counts: BTreeMap<String, usize>,
}

impl LayeredScanReport {
    /// Returns all overrides that were not explicitly listed in `allowed_overrides`.
    pub fn unexpected_overrides(&self) -> Vec<&AssetOverride> {
        self.overrides.iter().filter(|o| !o.allowed).collect()
    }
}

/// Scans resolved mounts in priority order (`index 0` wins) and merges them into one
/// [`AssetManifest`] with `layer:<id>` tags, cross-layer dependency resolution, and override tracking.
pub fn scan_layered_mounts(
    req: &LayeredScanRequest<'_>,
    cfg: &ScanConfig,
) -> Result<LayeredScanReport, AssetDbError> {
    let mut merged = AssetManifest {
        schema_version: 1,
        manifest_revision: cfg.manifest_revision,
        root_label: cfg.root_label.clone(),
        entries: BTreeMap::new(),
    };
    let mut override_map: BTreeMap<String, AssetOverride> = BTreeMap::new();
    let mut layer_entry_counts: BTreeMap<String, usize> = BTreeMap::new();
    let prefix_slashes: Vec<String> = req.known_prefixes.iter().map(|p| format!("{p}/")).collect();

    for mount in req.mounts {
        if !mount.exists {
            continue;
        }
        let mount_cfg = ScanConfig {
            root_label: format!("{}:{}", mount.layer_id, mount.prefix),
            chunk_size_bytes: cfg.chunk_size_bytes,
            compute_content_hash: cfg.compute_content_hash,
            manifest_revision: cfg.manifest_revision,
        };
        let sub = scan_directory(&mount.dir, &mount_cfg)?;
        for (rel, mut entry) in sub.entries {
            let prefixed = format!("{}/{}", mount.prefix, rel);
            if let Some(winner) = merged.entries.get(&prefixed) {
                let winner_layer = winner
                    .tags
                    .iter()
                    .find_map(|t| t.strip_prefix("layer:"))
                    .unwrap_or("unknown")
                    .to_owned();
                let allowed = req.allowed_overrides.contains(&prefixed);
                let ovr = override_map
                    .entry(prefixed.clone())
                    .or_insert_with(|| AssetOverride {
                        logical_path: prefixed,
                        winner_layer,
                        shadowed_layers: Vec::new(),
                        allowed,
                    });
                if !ovr.shadowed_layers.iter().any(|l| l == &mount.layer_id) {
                    ovr.shadowed_layers.push(mount.layer_id.clone());
                }
                continue;
            }

            entry.logical_path = prefixed.clone();
            entry.guid = AssetGuid::from_logical_path(&prefixed);
            for dep in &mut entry.dependencies {
                let already_qualified = prefix_slashes.iter().any(|p| dep.starts_with(p));
                if !already_qualified {
                    *dep = format!("{}/{}", mount.prefix, dep);
                }
            }
            let layer_tag = format!("layer:{}", mount.layer_id);
            entry.tags.push(layer_tag);
            entry.tags.sort();
            entry.tags.dedup();

            *layer_entry_counts
                .entry(mount.layer_id.clone())
                .or_insert(0) += 1;
            merged.entries.insert(prefixed, entry);
        }
    }

    // Cross-layer alias pass (e.g. `.dds` -> `.png`, `.gltf` -> `.glb`).
    let all_keys: BTreeSet<String> = merged.entries.keys().cloned().collect();
    for entry in merged.entries.values_mut() {
        let mut resolved = Vec::with_capacity(entry.dependencies.len());
        let mut seen = BTreeSet::new();
        for dep in entry.dependencies.drain(..) {
            let final_dep = resolve_dependency_alias(&dep, &all_keys);
            if seen.insert(final_dep.clone()) {
                resolved.push(final_dep);
            }
        }
        entry.dependencies = resolved;
    }

    Ok(LayeredScanReport {
        manifest: merged,
        overrides: override_map.into_values().collect(),
        layer_entry_counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_db::AssetDb;
    use std::fs;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ubuntunux_layered_scan_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn layered_scan_resolves_cross_layer_deps_and_tracks_overrides() {
        let root = temp_dir("basic");
        let game_assets = root.join("game/assets");
        let engine_assets = root.join("engine/assets");
        fs::create_dir_all(game_assets.join("models")).unwrap();
        fs::create_dir_all(game_assets.join("textures")).unwrap();
        fs::create_dir_all(engine_assets.join("meshes/engine")).unwrap();
        fs::create_dir_all(engine_assets.join("textures")).unwrap();

        fs::write(
            engine_assets.join("meshes/engine/unit_cube.gltf"),
            r#"{"asset":{"version":"2.0"},"meshes":[]}"#,
        )
        .unwrap();
        fs::write(
            engine_assets.join("textures/allowed_tex.png"),
            b"engine_allowed",
        )
        .unwrap();
        fs::write(
            engine_assets.join("textures/unlisted_tex.png"),
            b"engine_unlisted",
        )
        .unwrap();
        fs::write(
            game_assets.join("textures/allowed_tex.png"),
            b"game_allowed",
        )
        .unwrap();
        fs::write(
            game_assets.join("textures/unlisted_tex.png"),
            b"game_unlisted",
        )
        .unwrap();
        fs::write(
            game_assets.join("models/hero.model"),
            r#"{
                "schema_version": 2,
                "mesh_path": "assets/meshes/engine/unit_cube.gltf",
                "material_slots": []
            }"#,
        )
        .unwrap();

        let mounts = vec![
            ResolvedLayerMount {
                layer_id: "game".to_owned(),
                prefix: "assets".to_owned(),
                dir: game_assets,
                exists: true,
            },
            ResolvedLayerMount {
                layer_id: "engine".to_owned(),
                prefix: "assets".to_owned(),
                dir: engine_assets,
                exists: true,
            },
        ];
        let mut known_prefixes = BTreeSet::new();
        known_prefixes.insert("assets".to_owned());
        let mut allowed_overrides = BTreeSet::new();
        allowed_overrides.insert("assets/textures/allowed_tex.png".to_owned());

        let report = scan_layered_mounts(
            &LayeredScanRequest {
                mounts: &mounts,
                known_prefixes,
                allowed_overrides,
            },
            &ScanConfig::new("test_stack"),
        )
        .unwrap();

        let db = AssetDb::from_manifest(report.manifest.clone());
        assert!(db.validate_references().is_empty());

        let hero = report
            .manifest
            .entries
            .get("assets/models/hero.model")
            .unwrap();
        assert!(hero.tags.iter().any(|t| t == "layer:game"));
        let cube = report
            .manifest
            .entries
            .get("assets/meshes/engine/unit_cube.gltf")
            .unwrap();
        assert!(cube.tags.iter().any(|t| t == "layer:engine"));

        assert_eq!(report.layer_entry_counts.get("game"), Some(&3));
        assert_eq!(report.layer_entry_counts.get("engine"), Some(&1));
        assert_eq!(report.overrides.len(), 2);
        let unexpected = report.unexpected_overrides();
        assert_eq!(unexpected.len(), 1);
        assert_eq!(
            unexpected[0].logical_path,
            "assets/textures/unlisted_tex.png"
        );
        assert_eq!(unexpected[0].winner_layer, "game");
        assert_eq!(unexpected[0].shadowed_layers, vec!["engine"]);

        let _ = fs::remove_dir_all(&root);
    }
}
