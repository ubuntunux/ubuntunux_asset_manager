use crate::asset_io::{AssetIoError, normalize_logical_path};
use core_ids::AssetGuid;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// High-level asset classification recorded in `asset_manifest.json`.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AssetKind {
    Mesh,
    Model,
    MaterialInstance,
    Texture,
    Shader,
    Scene,
    GameData,
    AudioBank,
    AudioSource,
    Effect,
    Font,
    #[default]
    Other,
}

impl AssetKind {
    pub fn as_tag(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Model => "model",
            Self::MaterialInstance => "material_instance",
            Self::Texture => "texture",
            Self::Shader => "shader",
            Self::Scene => "scene",
            Self::GameData => "game_data",
            Self::AudioBank => "audio_bank",
            Self::AudioSource => "audio_source",
            Self::Effect => "effect",
            Self::Font => "font",
            Self::Other => "other",
        }
    }
}

/// Compression codec used in `UBPK` archives and `L3` CAS disk cache (`ADR-010`).
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CacheCompression {
    None,
    #[default]
    Lz4,
    Zstd,
}

impl CacheCompression {
    pub fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Lz4 => 1,
            Self::Zstd => 2,
        }
    }

    pub fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::Lz4),
            2 => Some(Self::Zstd),
            _ => None,
        }
    }
}

/// Lightweight automatically extracted physical/GPU metrics per asset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetMetrics {
    pub dimensions_m: Option<[f32; 3]>,
    pub vertex_count: Option<u64>,
    pub triangle_count: Option<u64>,
    pub bone_count: Option<u32>,
    pub has_collision: bool,
    pub collision_type: Option<String>,
    pub texture_width: Option<u32>,
    pub texture_height: Option<u32>,
    pub mip_count: Option<u32>,
    pub vram_bytes: u64,
}

/// Content-addressed chunk descriptor for streaming/pak integrity verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CasChunkSpec {
    pub chunk_index: u32,
    pub offset: u64,
    pub size_bytes: u64,
    pub blake3_hex: String,
    pub compression: CacheCompression,
}

/// Single asset entry in `asset_manifest.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetManifestEntry {
    pub guid: AssetGuid,
    pub logical_path: String,
    pub kind: AssetKind,
    pub size_bytes: u64,
    pub content_blake3: String,
    pub chunks: Vec<CasChunkSpec>,
    pub tags: Vec<String>,
    pub dependencies: Vec<String>,
    pub metrics: AssetMetrics,
}

/// Canonical deterministic asset manifest ordered by normalized logical path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetManifest {
    pub schema_version: u32,
    pub manifest_revision: u64,
    pub root_label: String,
    pub entries: BTreeMap<String, AssetManifestEntry>,
}

impl Default for AssetManifest {
    fn default() -> Self {
        Self {
            schema_version: 1,
            manifest_revision: 1,
            root_label: String::new(),
            entries: BTreeMap::new(),
        }
    }
}

/// Ed25519-signed envelope around [`AssetManifest`] (`ADR-007`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SignedAssetManifest {
    pub manifest: AssetManifest,
    pub signer_public_key_hex: String,
    pub signature_hex: String,
    pub canonical_manifest_blake3: String,
}

/// Missing asset reference reported by DAG validation or impact dry-runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BrokenReference {
    pub source_path: String,
    pub missing_target: String,
}

/// Dry-run impact analysis across the multi-hop reverse dependency DAG.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ImpactDryRunReport {
    pub target_paths: Vec<String>,
    pub direct_dependents: Vec<String>,
    pub transitive_dependents: Vec<String>,
    pub broken_references: Vec<BrokenReference>,
    pub impacted_vram_bytes: u64,
    pub impacted_count: usize,
}

/// Metadata record for a committed atomic manifest snapshot used by rollback.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ManifestRollbackRecord {
    pub revision: u64,
    pub manifest_blake3: String,
    pub entry_count: usize,
    pub snapshot_file: String,
}

/// Data-only security limits enforced across streaming, pak, and L3 cache layers (`ADR-007`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DataOnlyLimits {
    pub max_asset_bytes: u64,
    pub max_manifest_bytes: u64,
    pub max_chunk_bytes: u64,
    pub forbidden_extensions: Vec<String>,
}

impl Default for DataOnlyLimits {
    fn default() -> Self {
        Self {
            max_asset_bytes: 64 * 1024 * 1024,
            max_manifest_bytes: 32 * 1024 * 1024,
            max_chunk_bytes: 4 * 1024 * 1024,
            forbidden_extensions: vec![
                "dll", "so", "dylib", "exe", "sh", "bat", "cmd", "ps1", "wasm", "js", "py", "com",
                "msi",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
        }
    }
}

impl DataOnlyLimits {
    /// Normalizes a logical path and rejects executable/script extensions (`ADR-007`).
    pub fn validate_path(&self, logical_path: &str) -> Result<String, AssetIoError> {
        let normalized = normalize_logical_path(logical_path)?;
        if let Some(ext) = normalized.rsplit('/').next().and_then(|name| {
            let dot = name.rfind('.')?;
            if dot == 0 {
                None
            } else {
                Some(&name[dot + 1..])
            }
        }) {
            let ext_lower = ext.to_ascii_lowercase();
            if self
                .forbidden_extensions
                .iter()
                .any(|f| f.eq_ignore_ascii_case(&ext_lower))
            {
                return Err(AssetIoError::ForbiddenExtension {
                    path: normalized,
                    extension: ext_lower,
                });
            }
        }
        Ok(normalized)
    }

    /// Rejects payloads exceeding `max_asset_bytes`.
    pub fn validate_size(&self, logical_path: &str, size_bytes: u64) -> Result<(), AssetIoError> {
        if size_bytes > self.max_asset_bytes {
            return Err(AssetIoError::SizeLimitExceeded {
                path: logical_path.to_owned(),
                size_bytes,
                max_bytes: self.max_asset_bytes,
            });
        }
        Ok(())
    }

    /// Rejects chunk payloads exceeding `max_chunk_bytes`.
    pub fn validate_chunk_size(
        &self,
        logical_path: &str,
        size_bytes: u64,
    ) -> Result<(), AssetIoError> {
        if size_bytes > self.max_chunk_bytes {
            return Err(AssetIoError::SizeLimitExceeded {
                path: logical_path.to_owned(),
                size_bytes,
                max_bytes: self.max_chunk_bytes,
            });
        }
        Ok(())
    }
}
