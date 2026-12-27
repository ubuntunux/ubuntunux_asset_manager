use std::collections::BTreeMap;
use thiserror::Error;

/// Error returned by [`VirtualAssetIo`] providers.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum AssetIoError {
    #[error("invalid logical asset path '{path}': {reason}")]
    InvalidLogicalPath { path: String, reason: String },
    #[error("asset not found: '{path}'")]
    NotFound { path: String },
    #[error("failed to read asset '{path}': {detail}")]
    IoFailure { path: String, detail: String },
    #[error("manifest signature invalid: {detail}")]
    SignatureInvalid { detail: String },
    #[error("integrity mismatch for '{path}': expected {expected}, actual {actual}")]
    IntegrityMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("size limit exceeded for '{path}': {size_bytes} bytes > max {max_bytes} bytes")]
    SizeLimitExceeded {
        path: String,
        size_bytes: u64,
        max_bytes: u64,
    },
    #[error("forbidden executable/script extension '.{extension}' on asset '{path}'")]
    ForbiddenExtension { path: String, extension: String },
    #[error("asset request cancelled for '{path}' (epoch {epoch})")]
    Cancelled { path: String, epoch: u64 },
}

/// Normalizes a logical asset path and rejects traversal or unsafe patterns (`ADR-007`).
///
/// Rules:
/// - Converts `\` to `/`.
/// - Trims leading `/` and `./` segments.
/// - Rejects empty paths, NUL bytes, drive letters (`:`), and any `..` segment.
pub fn normalize_logical_path(raw: &str) -> Result<String, AssetIoError> {
    if raw.contains('\0') {
        return Err(AssetIoError::InvalidLogicalPath {
            path: raw.to_owned(),
            reason: "contains NUL byte".to_owned(),
        });
    }
    if raw.contains(':') {
        return Err(AssetIoError::InvalidLogicalPath {
            path: raw.to_owned(),
            reason: "contains forbidden drive/scheme separator ':'".to_owned(),
        });
    }

    let replaced = raw.replace('\\', "/");
    let mut parts = Vec::new();
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(AssetIoError::InvalidLogicalPath {
                path: raw.to_owned(),
                reason: "parent directory traversal '..' is forbidden".to_owned(),
            });
        }
        parts.push(seg);
    }

    if parts.is_empty() {
        return Err(AssetIoError::InvalidLogicalPath {
            path: raw.to_owned(),
            reason: "path is empty after normalization".to_owned(),
        });
    }

    Ok(parts.join("/"))
}

/// Read-only asset IO boundary injected into Layer 2 renderers and decoders (`ADR-007`).
///
/// Keeps `engine_render` free of direct `std::fs` calls while allowing CLI/runtime shells
/// to mount local filesystems, pak archives, or verified streaming caches.
pub trait VirtualAssetIo: Send + Sync {
    fn read_bytes(&self, logical_path: &str) -> Result<Vec<u8>, AssetIoError>;
    fn exists(&self, logical_path: &str) -> bool;
}

/// Pure in-memory [`VirtualAssetIo`] provider for deterministic zero-FS tests.
#[derive(Clone, Debug, Default)]
pub struct InMemoryAssetIo {
    entries: BTreeMap<String, Vec<u8>>,
}

impl InMemoryAssetIo {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, logical_path: &str, bytes: Vec<u8>) -> Result<(), AssetIoError> {
        let key = normalize_logical_path(logical_path)?;
        self.entries.insert(key, bytes);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl VirtualAssetIo for InMemoryAssetIo {
    fn read_bytes(&self, logical_path: &str) -> Result<Vec<u8>, AssetIoError> {
        let key = normalize_logical_path(logical_path)?;
        self.entries
            .get(&key)
            .cloned()
            .ok_or(AssetIoError::NotFound { path: key })
    }

    fn exists(&self, logical_path: &str) -> bool {
        normalize_logical_path(logical_path)
            .map(|key| self.entries.contains_key(&key))
            .unwrap_or(false)
    }
}
