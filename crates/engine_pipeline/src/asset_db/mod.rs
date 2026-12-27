//! Content-addressed asset manifest database, multi-hop reverse dependency DAG,
//! Ed25519 manifest signing, and atomic rollback store (`Phase 1-A`).

mod layered;
mod metadata;
mod rollback;
mod scanner;
mod signing;

pub use layered::{AssetOverride, LayeredScanReport, LayeredScanRequest, scan_layered_mounts};
pub use rollback::ManifestHistoryStore;
pub use scanner::{ScanConfig, scan_directory};
pub use signing::{
    AssetSigningKeypair, canonical_manifest_bytes, decode_hex_32, encode_hex, sign_manifest,
    verify_signed_manifest,
};

use core_schema::{
    AssetKind, AssetManifest, AssetManifestEntry, BrokenReference, ImpactDryRunReport,
    normalize_logical_path,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AssetDbError {
    #[error("IO error at '{path}': {detail}")]
    Io { path: PathBuf, detail: String },
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid path '{path}': {reason}")]
    InvalidPath { path: String, reason: String },
    #[error("invalid hex key/signature: {0}")]
    InvalidHex(String),
    #[error("manifest signature verification failed: {0}")]
    SignatureInvalid(String),
    #[error("manifest integrity mismatch: expected {expected}, actual {actual}")]
    IntegrityMismatch { expected: String, actual: String },
    #[error("manifest revision {0} not found in history store")]
    RevisionNotFound(u64),
    #[error("directory does not exist: '{0}'")]
    MissingDirectory(PathBuf),
}

/// Indexed in-memory view over an [`AssetManifest`] with forward and reverse dependency DAGs.
#[derive(Clone, Debug)]
pub struct AssetDb {
    manifest: AssetManifest,
    forward_deps: BTreeMap<String, BTreeSet<String>>,
    reverse_deps: BTreeMap<String, BTreeSet<String>>,
}

impl AssetDb {
    pub fn from_manifest(manifest: AssetManifest) -> Self {
        let mut forward_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut reverse_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for (path, entry) in &manifest.entries {
            let fwd = forward_deps.entry(path.clone()).or_default();
            for dep in &entry.dependencies {
                if let Ok(norm) = normalize_logical_path(dep) {
                    fwd.insert(norm.clone());
                    reverse_deps.entry(norm).or_default().insert(path.clone());
                }
            }
        }

        Self {
            manifest,
            forward_deps,
            reverse_deps,
        }
    }

    pub fn manifest(&self) -> &AssetManifest {
        &self.manifest
    }

    pub fn get(&self, logical_path: &str) -> Option<&AssetManifestEntry> {
        let norm = normalize_logical_path(logical_path).ok()?;
        self.manifest.entries.get(&norm)
    }

    pub fn forward_dependencies(&self, logical_path: &str) -> Vec<String> {
        normalize_logical_path(logical_path)
            .ok()
            .and_then(|norm| self.forward_deps.get(&norm))
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn reverse_dependencies(&self, logical_path: &str) -> Vec<String> {
        normalize_logical_path(logical_path)
            .ok()
            .and_then(|norm| self.reverse_deps.get(&norm))
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Returns all entries matching every requested tag (case-sensitive, sorted by path).
    pub fn search_by_tags(&self, required_tags: &[&str]) -> Vec<&AssetManifestEntry> {
        self.manifest
            .entries
            .values()
            .filter(|entry| {
                required_tags
                    .iter()
                    .all(|tag| entry.tags.iter().any(|t| t == tag))
            })
            .collect()
    }

    /// Returns all entries matching `kind` sorted by normalized logical path.
    pub fn search_by_kind(&self, kind: AssetKind) -> Vec<&AssetManifestEntry> {
        self.manifest
            .entries
            .values()
            .filter(|entry| entry.kind == kind)
            .collect()
    }

    /// Finds every dependency edge whose target does not exist in `manifest.entries`.
    pub fn validate_references(&self) -> Vec<BrokenReference> {
        let mut broken = Vec::new();
        for (source, deps) in &self.forward_deps {
            for target in deps {
                if !self.manifest.entries.contains_key(target) {
                    broken.push(BrokenReference {
                        source_path: source.clone(),
                        missing_target: target.clone(),
                    });
                }
            }
        }
        broken
    }

    /// Computes a dry-run multi-hop reverse-DAG impact report for modifying or removing `targets`.
    pub fn impact_dry_run(&self, targets: &[String]) -> ImpactDryRunReport {
        let mut normalized_targets: Vec<String> = targets
            .iter()
            .filter_map(|t| normalize_logical_path(t).ok())
            .collect();
        normalized_targets.sort();
        normalized_targets.dedup();

        let target_set: BTreeSet<String> = normalized_targets.iter().cloned().collect();
        let mut direct: BTreeSet<String> = BTreeSet::new();
        let mut transitive: BTreeSet<String> = BTreeSet::new();
        let mut visited: BTreeSet<String> = target_set.clone();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();

        for target in &normalized_targets {
            if let Some(parents) = self.reverse_deps.get(target) {
                for parent in parents {
                    if !target_set.contains(parent) {
                        direct.insert(parent.clone());
                    }
                    if visited.insert(parent.clone()) {
                        queue.push_back((parent.clone(), 1));
                    }
                }
            }
        }

        while let Some((node, depth)) = queue.pop_front() {
            if depth >= 2 && !target_set.contains(&node) {
                transitive.insert(node.clone());
            }
            if let Some(parents) = self.reverse_deps.get(&node) {
                for parent in parents {
                    if visited.insert(parent.clone()) {
                        queue.push_back((parent.clone(), depth + 1));
                    }
                }
            }
        }

        let mut impacted_vram_bytes = 0u64;
        for path in target_set
            .iter()
            .chain(direct.iter())
            .chain(transitive.iter())
        {
            if let Some(entry) = self.manifest.entries.get(path) {
                impacted_vram_bytes = impacted_vram_bytes.saturating_add(entry.metrics.vram_bytes);
            }
        }

        let mut broken_references = Vec::new();
        for path in target_set
            .iter()
            .chain(direct.iter())
            .chain(transitive.iter())
        {
            if let Some(deps) = self.forward_deps.get(path) {
                for dep in deps {
                    if !self.manifest.entries.contains_key(dep) {
                        broken_references.push(BrokenReference {
                            source_path: path.clone(),
                            missing_target: dep.clone(),
                        });
                    }
                }
            }
        }

        let impacted_count = direct.len() + transitive.len();
        ImpactDryRunReport {
            target_paths: normalized_targets,
            direct_dependents: direct.into_iter().collect(),
            transitive_dependents: transitive.into_iter().collect(),
            broken_references,
            impacted_vram_bytes,
            impacted_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ubuntunux_asset_db_{tag}_{}_{n}",
            std::process::id()
        ))
    }

    fn write_minimal_dds(
        path: &std::path::Path,
        width: u32,
        height: u32,
        mips: u32,
        fourcc: &[u8; 4],
    ) {
        let mut buf = vec![0u8; 128];
        buf[0..4].copy_from_slice(b"DDS ");
        buf[4..8].copy_from_slice(&124u32.to_le_bytes());
        buf[12..16].copy_from_slice(&height.to_le_bytes());
        buf[16..20].copy_from_slice(&width.to_le_bytes());
        buf[28..32].copy_from_slice(&mips.to_le_bytes());
        buf[80..84].copy_from_slice(&0x04u32.to_le_bytes()); // DDPF_FOURCC
        buf[84..88].copy_from_slice(fourcc);
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn scan_builds_multihop_dag_detects_broken_refs_and_computes_impact() {
        let root = unique_tmp_dir("dag");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("textures/props")).unwrap();
        fs::create_dir_all(root.join("meshes/props")).unwrap();
        fs::create_dir_all(root.join("material_instances/props")).unwrap();
        fs::create_dir_all(root.join("models/props")).unwrap();
        fs::create_dir_all(root.join("scenes")).unwrap();

        write_minimal_dds(&root.join("textures/props/stone.dds"), 64, 64, 7, b"DXT1");
        fs::write(
            root.join("meshes/props/stone.gltf"),
            serde_json::json!({
                "asset": { "version": "2.0" },
                "accessors": [
                    { "count": 24, "min": [-1.0, 0.0, -1.0], "max": [1.0, 2.0, 1.0] },
                    { "count": 36 }
                ],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
                "skins": [{ "joints": [0, 1, 2] }]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            root.join("material_instances/props/stone.matinst"),
            serde_json::json!({
                "material_name": "common/render_static_object",
                "material_parameters": {
                    "textureBase": "props/stone",
                    "textureMissing": "props/does_not_exist"
                }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            root.join("models/props/stone.model"),
            serde_json::json!({
                "_mesh": "props/stone",
                "_material_instances": ["props/stone"],
                "_collision": { "_collision_type": "BOX" }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            root.join("scenes/demo.scene"),
            serde_json::json!({
                "_static_objects": {
                    "stone_a": { "_model_data_name": "props/stone" }
                }
            })
            .to_string(),
        )
        .unwrap();

        let manifest = scan_directory(&root, &ScanConfig::new("fixture")).unwrap();
        assert_eq!(manifest.entries.len(), 5);

        let db = AssetDb::from_manifest(manifest);
        let tex = db.get("textures/props/stone.dds").unwrap();
        assert_eq!(tex.metrics.texture_width, Some(64));
        assert_eq!(tex.metrics.mip_count, Some(7));
        assert!(tex.metrics.vram_bytes > 0);

        let mesh = db.get("meshes/props/stone.gltf").unwrap();
        assert_eq!(mesh.metrics.vertex_count, Some(24));
        assert_eq!(mesh.metrics.triangle_count, Some(12));
        assert_eq!(mesh.metrics.bone_count, Some(3));
        assert!(mesh.tags.iter().any(|t| t == "has_skeleton"));

        let model = db.get("models/props/stone.model").unwrap();
        assert!(model.metrics.has_collision);
        assert!(model.tags.iter().any(|t| t == "has_collision"));

        let broken = db.validate_references();
        assert_eq!(broken.len(), 1);
        assert_eq!(
            broken[0].source_path,
            "material_instances/props/stone.matinst"
        );
        assert!(broken[0].missing_target.contains("does_not_exist"));

        let impact = db.impact_dry_run(&["textures/props/stone.dds".to_owned()]);
        assert_eq!(
            impact.direct_dependents,
            vec!["material_instances/props/stone.matinst".to_owned()]
        );
        assert_eq!(
            impact.transitive_dependents,
            vec![
                "models/props/stone.model".to_owned(),
                "scenes/demo.scene".to_owned()
            ]
        );
        assert!(impact.impacted_vram_bytes > 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn signing_verification_and_atomic_rollback_work() {
        let hist_dir = unique_tmp_dir("history");
        let _ = fs::remove_dir_all(&hist_dir);

        let key = AssetSigningKeypair::from_seed_bytes([7u8; 32]);
        let mut m1 = AssetManifest {
            manifest_revision: 1,
            root_label: "test".to_owned(),
            ..AssetManifest::default()
        };
        m1.entries.insert(
            "a.bin".to_owned(),
            AssetManifestEntry {
                guid: core_ids::AssetGuid::from_logical_path("a.bin"),
                logical_path: "a.bin".to_owned(),
                kind: AssetKind::Other,
                size_bytes: 3,
                content_blake3: blake3::hash(b"abc").to_hex().to_string(),
                chunks: vec![],
                tags: vec!["kind:other".to_owned()],
                dependencies: vec![],
                metrics: core_schema::AssetMetrics::default(),
            },
        );

        let signed = sign_manifest(&m1, &key).unwrap();
        assert!(verify_signed_manifest(&signed, &key.public_key_bytes()).is_ok());

        let mut tampered = signed.clone();
        tampered.manifest.manifest_revision = 99;
        assert!(verify_signed_manifest(&tampered, &key.public_key_bytes()).is_err());

        let store = ManifestHistoryStore::open(&hist_dir);
        let r1 = store.commit(&m1).unwrap();
        let mut m2 = m1.clone();
        m2.manifest_revision = 2;
        m2.root_label = "updated".to_owned();
        let r2 = store.commit(&m2).unwrap();
        assert_eq!(r1.revision, 1);
        assert_eq!(r2.revision, 2);
        assert_eq!(store.list_revisions().unwrap().len(), 2);

        let restored = store.rollback_to(1).unwrap();
        assert_eq!(restored, m1);

        let _ = fs::remove_dir_all(&hist_dir);
    }
}
