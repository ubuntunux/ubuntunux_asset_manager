use crate::asset_io::normalize_logical_path;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;
use thiserror::Error;

/// Canonical manifest filename placed at the root of an engine or game asset layer.
pub const ASSET_LAYER_FILE_NAME: &str = "asset_layer.json";

/// Current schema version for [`AssetLayerManifest`].
pub const ASSET_LAYER_SCHEMA_VERSION: u32 = 1;

/// Role of an asset layer in the overlay stack (`ADR-012`).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AssetLayerKind {
    Engine,
    Game,
}

impl AssetLayerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::Game => "game",
        }
    }
}

/// Maps a logical VFS prefix (e.g. `"assets"`) to a relative directory within a layer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssetLayerMount {
    pub prefix: String,
    pub dir: String,
}

/// Pure data descriptor (`asset_layer.json`) declaring an asset layer's identity,
/// owned mount prefixes, parent layers, and explicitly permitted overrides (`ADR-012`).
///
/// Unknown fields are ignored to preserve additive-only schema evolution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AssetLayerManifest {
    pub schema_version: u32,
    pub layer_id: String,
    pub kind: AssetLayerKind,
    pub mounts: Vec<AssetLayerMount>,
    #[serde(default)]
    pub source_dir: Option<String>,
    #[serde(default)]
    pub parents: Vec<String>,
    #[serde(default)]
    pub allowed_overrides: Vec<String>,
}

/// Concrete filesystem mount produced after resolving an asset layer stack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedLayerMount {
    pub layer_id: String,
    pub prefix: String,
    pub dir: PathBuf,
    pub exists: bool,
}

/// Errors produced when validating or resolving asset layer manifests and stacks.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AssetLayerError {
    #[error("invalid asset layer '{layer}': {reason}")]
    Invalid { layer: String, reason: String },
    #[error("IO error accessing asset layer path '{path}': {detail}")]
    Io { path: String, detail: String },
    #[error("failed to parse asset layer manifest '{path}': {detail}")]
    Parse { path: String, detail: String },
    #[error("asset layer manifest not found: '{path}'")]
    NotFound { path: String },
    #[error("asset layer parent cycle detected at '{path}'")]
    Cycle { path: String },
    #[error("duplicate asset layer_id '{layer_id}'")]
    DuplicateLayerId { layer_id: String },
    #[error("asset layer parent chain exceeded max depth {max_depth}")]
    DepthExceeded { max_depth: usize },
    #[error("engine layer '{child}' cannot inherit from game layer '{parent}'")]
    KindOrder { child: String, parent: String },
}

fn is_valid_layer_ident(raw: &str) -> bool {
    let mut bytes = raw.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn validate_layer_rel_dir(layer: &str, field: &str, raw: &str) -> Result<String, AssetLayerError> {
    if raw.starts_with('/') || raw.starts_with('\\') {
        return Err(AssetLayerError::Invalid {
            layer: layer.to_owned(),
            reason: format!("{field} '{raw}' must be a relative path"),
        });
    }
    normalize_logical_path(raw).map_err(|err| AssetLayerError::Invalid {
        layer: layer.to_owned(),
        reason: format!("{field} is invalid: {err}"),
    })
}

impl AssetLayerManifest {
    /// Validates manifest fields and invariants without touching the filesystem.
    /// Rules are mirrored in `blender_addon_v2/asset_layer.py`.
    pub fn validate(&self) -> Result<(), AssetLayerError> {
        let layer = &self.layer_id;
        if self.schema_version != ASSET_LAYER_SCHEMA_VERSION {
            return Err(AssetLayerError::Invalid {
                layer: layer.clone(),
                reason: format!(
                    "unsupported schema_version {} (expected {})",
                    self.schema_version, ASSET_LAYER_SCHEMA_VERSION
                ),
            });
        }
        if !is_valid_layer_ident(&self.layer_id) {
            return Err(AssetLayerError::Invalid {
                layer: layer.clone(),
                reason: format!(
                    "layer_id '{}' must match ^[a-z0-9][a-z0-9_-]*$",
                    self.layer_id
                ),
            });
        }
        if self.mounts.is_empty() {
            return Err(AssetLayerError::Invalid {
                layer: layer.clone(),
                reason: "mounts must not be empty".to_owned(),
            });
        }

        let mut seen_prefixes = BTreeSet::new();
        for mount in &self.mounts {
            if !is_valid_layer_ident(&mount.prefix) {
                return Err(AssetLayerError::Invalid {
                    layer: layer.clone(),
                    reason: format!(
                        "mount prefix '{}' must be a single segment matching ^[a-z0-9][a-z0-9_-]*$",
                        mount.prefix
                    ),
                });
            }
            if !seen_prefixes.insert(mount.prefix.clone()) {
                return Err(AssetLayerError::Invalid {
                    layer: layer.clone(),
                    reason: format!("duplicate mount prefix '{}'", mount.prefix),
                });
            }
            validate_layer_rel_dir(layer, "mount dir", &mount.dir)?;
        }

        if let Some(src) = &self.source_dir {
            validate_layer_rel_dir(layer, "source_dir", src)?;
        }

        for parent in &self.parents {
            if parent.is_empty()
                || parent.contains('\0')
                || parent.contains(':')
                || parent.starts_with('/')
                || parent.starts_with('\\')
            {
                return Err(AssetLayerError::Invalid {
                    layer: layer.clone(),
                    reason: format!(
                        "parent path '{parent}' must be a non-empty relative path without ':' or NUL"
                    ),
                });
            }
        }

        for ovr in &self.allowed_overrides {
            if ovr.starts_with('/') || ovr.starts_with('\\') {
                return Err(AssetLayerError::Invalid {
                    layer: layer.clone(),
                    reason: format!("allowed_overrides entry '{ovr}' must not start with '/'"),
                });
            }
            let norm = normalize_logical_path(ovr).map_err(|err| AssetLayerError::Invalid {
                layer: layer.clone(),
                reason: format!("allowed_overrides entry '{ovr}' is invalid: {err}"),
            })?;
            let first = norm.split('/').next().unwrap_or("");
            if !seen_prefixes.contains(first) {
                return Err(AssetLayerError::Invalid {
                    layer: layer.clone(),
                    reason: format!(
                        "allowed_overrides entry '{ovr}' uses prefix '{first}' not mounted by layer '{layer}'"
                    ),
                });
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_game_manifest() -> AssetLayerManifest {
        AssetLayerManifest {
            schema_version: ASSET_LAYER_SCHEMA_VERSION,
            layer_id: "golden_hammer".to_owned(),
            kind: AssetLayerKind::Game,
            mounts: vec![
                AssetLayerMount {
                    prefix: "assets".to_owned(),
                    dir: "assets".to_owned(),
                },
                AssetLayerMount {
                    prefix: "game_data".to_owned(),
                    dir: "game_data".to_owned(),
                },
            ],
            source_dir: Some("assets_src".to_owned()),
            parents: vec!["ubuntunux-engine".to_owned()],
            allowed_overrides: vec!["assets/meshes/engine/unit_cube.gltf".to_owned()],
        }
    }

    #[test]
    fn valid_engine_and_game_manifests_roundtrip_and_validate() {
        let engine = AssetLayerManifest {
            schema_version: 1,
            layer_id: "ubuntunux-engine".to_owned(),
            kind: AssetLayerKind::Engine,
            mounts: vec![
                AssetLayerMount {
                    prefix: "assets".to_owned(),
                    dir: "assets".to_owned(),
                },
                AssetLayerMount {
                    prefix: "shaders".to_owned(),
                    dir: "shaders".to_owned(),
                },
            ],
            source_dir: Some("assets_src".to_owned()),
            parents: vec![],
            allowed_overrides: vec![],
        };
        engine.validate().unwrap();
        let game = sample_game_manifest();
        game.validate().unwrap();
        let raw = serde_json::to_string(&game).unwrap();
        let decoded: AssetLayerManifest = serde_json::from_str(&raw).unwrap();
        assert_eq!(decoded, game);

        // Unknown fields must be ignored (additive evolution).
        let extra = r#"{
            "schema_version": 1,
            "layer_id": "test_layer",
            "kind": "game",
            "mounts": [{"prefix": "assets", "dir": "assets"}],
            "future_field": true
        }"#;
        let parsed: AssetLayerManifest = serde_json::from_str(extra).unwrap();
        parsed.validate().unwrap();
    }

    #[test]
    fn invalid_manifests_are_rejected_for_every_rule() {
        let mut m = sample_game_manifest();
        m.schema_version = 2;
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.layer_id = "BadId".to_owned();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.mounts.clear();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.mounts[0].prefix = "assets/nested".to_owned();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.mounts[1].prefix = "assets".to_owned();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.mounts[0].dir = "../escape".to_owned();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.mounts[0].dir = "/abs/assets".to_owned();
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.source_dir = Some("../src".to_owned());
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.parents = vec!["/abs/parent".to_owned()];
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.parents = vec!["C:/parent".to_owned()];
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.allowed_overrides = vec!["shaders/foo.slang".to_owned()];
        assert!(m.validate().is_err());

        let mut m = sample_game_manifest();
        m.allowed_overrides = vec!["assets/../escape".to_owned()];
        assert!(m.validate().is_err());

        // Relative parent traversal `..` is explicitly permitted.
        let mut m = sample_game_manifest();
        m.parents = vec!["../shared-engine".to_owned()];
        assert!(m.validate().is_ok());
    }
}
