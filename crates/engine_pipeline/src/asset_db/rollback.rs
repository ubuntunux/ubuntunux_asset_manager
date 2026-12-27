use super::{AssetDbError, canonical_manifest_bytes};
use core_schema::{AssetManifest, ManifestRollbackRecord};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

const CURRENT_FILE: &str = "current_manifest.json";
const HISTORY_INDEX_FILE: &str = "history_index.json";

/// Crash-safe atomic manifest snapshot and rollback store using `temp -> rename`.
#[derive(Clone, Debug)]
pub struct ManifestHistoryStore {
    dir: PathBuf,
}

impl ManifestHistoryStore {
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Atomically commits `manifest` as a versioned snapshot and updates `current_manifest.json`.
    pub fn commit(&self, manifest: &AssetManifest) -> Result<ManifestRollbackRecord, AssetDbError> {
        fs::create_dir_all(&self.dir).map_err(|err| AssetDbError::Io {
            path: self.dir.clone(),
            detail: err.to_string(),
        })?;

        let canonical = canonical_manifest_bytes(manifest)?;
        let hash_hex = blake3::hash(&canonical).to_hex().to_string();
        let short_hash = &hash_hex[..8];
        let snapshot_file = format!("rev_{:06}_{short_hash}.json", manifest.manifest_revision);

        let pretty = serde_json::to_vec_pretty(manifest)?;
        atomic_write(&self.dir.join(&snapshot_file), &pretty)?;
        atomic_write(&self.dir.join(CURRENT_FILE), &pretty)?;

        let record = ManifestRollbackRecord {
            revision: manifest.manifest_revision,
            manifest_blake3: hash_hex,
            entry_count: manifest.entries.len(),
            snapshot_file,
        };

        let mut records = self.list_revisions()?;
        records.retain(|r| r.revision != record.revision);
        records.push(record.clone());
        records.sort_by_key(|r| r.revision);
        let index_bytes = serde_json::to_vec_pretty(&records)?;
        atomic_write(&self.dir.join(HISTORY_INDEX_FILE), &index_bytes)?;

        Ok(record)
    }

    /// Lists committed snapshot records ordered ascending by revision.
    pub fn list_revisions(&self) -> Result<Vec<ManifestRollbackRecord>, AssetDbError> {
        let index_path = self.dir.join(HISTORY_INDEX_FILE);
        if !index_path.is_file() {
            return Ok(Vec::new());
        }
        let raw = fs::read(&index_path).map_err(|err| AssetDbError::Io {
            path: index_path,
            detail: err.to_string(),
        })?;
        let mut records: Vec<ManifestRollbackRecord> = serde_json::from_slice(&raw)?;
        records.sort_by_key(|r| r.revision);
        Ok(records)
    }

    /// Verifies snapshot integrity for `revision` and atomically restores `current_manifest.json`.
    pub fn rollback_to(&self, revision: u64) -> Result<AssetManifest, AssetDbError> {
        let records = self.list_revisions()?;
        let record = records
            .into_iter()
            .find(|r| r.revision == revision)
            .ok_or(AssetDbError::RevisionNotFound(revision))?;

        let snap_path = self.dir.join(&record.snapshot_file);
        let raw = fs::read(&snap_path).map_err(|err| AssetDbError::Io {
            path: snap_path,
            detail: err.to_string(),
        })?;
        let manifest: AssetManifest = serde_json::from_slice(&raw)?;
        let canonical = canonical_manifest_bytes(&manifest)?;
        let actual_hash = blake3::hash(&canonical).to_hex().to_string();
        if actual_hash != record.manifest_blake3 {
            return Err(AssetDbError::IntegrityMismatch {
                expected: record.manifest_blake3,
                actual: actual_hash,
            });
        }

        atomic_write(&self.dir.join(CURRENT_FILE), &raw)?;
        Ok(manifest)
    }
}

fn atomic_write(target: &Path, bytes: &[u8]) -> Result<(), AssetDbError> {
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("manifest");
    let temp = target.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    {
        let mut f = File::create(&temp).map_err(|err| AssetDbError::Io {
            path: temp.clone(),
            detail: err.to_string(),
        })?;
        f.write_all(bytes).map_err(|err| AssetDbError::Io {
            path: temp.clone(),
            detail: err.to_string(),
        })?;
        f.sync_all().map_err(|err| AssetDbError::Io {
            path: temp.clone(),
            detail: err.to_string(),
        })?;
    }
    fs::rename(&temp, target).map_err(|err| AssetDbError::Io {
        path: target.to_path_buf(),
        detail: err.to_string(),
    })?;
    Ok(())
}
