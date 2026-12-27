use super::AssetDbError;
use super::metadata::{extract_metadata_and_deps, resolve_dependency_alias};
use core_ids::AssetGuid;
use core_schema::{
    AssetKind, AssetManifest, AssetManifestEntry, CacheCompression, CasChunkSpec,
    normalize_logical_path,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const DEFAULT_CHUNK_SIZE_BYTES: u64 = 1024 * 1024;
const HIGH_VRAM_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
const STREAM_BUF_LEN: usize = 64 * 1024;

/// Configuration for deterministic directory scanning into an [`AssetManifest`].
#[derive(Clone, Debug)]
pub struct ScanConfig {
    pub root_label: String,
    pub chunk_size_bytes: u64,
    pub compute_content_hash: bool,
    pub manifest_revision: u64,
}

impl ScanConfig {
    pub fn new(root_label: impl Into<String>) -> Self {
        Self {
            root_label: root_label.into(),
            chunk_size_bytes: DEFAULT_CHUNK_SIZE_BYTES,
            compute_content_hash: true,
            manifest_revision: 1,
        }
    }
}

/// Scans `root` read-only in parallel using `rayon` and streaming `BLAKE3` buffers.
pub fn scan_directory(root: &Path, cfg: &ScanConfig) -> Result<AssetManifest, AssetDbError> {
    if !root.is_dir() {
        return Err(AssetDbError::MissingDirectory(root.to_path_buf()));
    }

    let mut files = Vec::new();
    collect_files_sorted(root, root, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let chunk_size = cfg.chunk_size_bytes.max(1024);
    let results: Result<Vec<AssetManifestEntry>, AssetDbError> = files
        .par_iter()
        .map(|(rel, abs)| process_file(rel, abs, chunk_size, cfg.compute_content_hash))
        .collect();
    let entries_vec = results?;

    let mut entries: BTreeMap<String, AssetManifestEntry> = entries_vec
        .into_iter()
        .map(|e| (e.logical_path.clone(), e))
        .collect();

    // Post-pass: resolve extension aliases (e.g. `.dds` vs `.png`) against scanned entries.
    let existing_paths: BTreeSet<String> = entries.keys().cloned().collect();
    for entry in entries.values_mut() {
        let mut resolved = Vec::with_capacity(entry.dependencies.len());
        let mut seen = BTreeSet::new();
        for dep in entry.dependencies.drain(..) {
            let final_dep = resolve_dependency_alias(&dep, &existing_paths);
            if seen.insert(final_dep.clone()) {
                resolved.push(final_dep);
            }
        }
        entry.dependencies = resolved;
    }

    Ok(AssetManifest {
        schema_version: 1,
        manifest_revision: cfg.manifest_revision,
        root_label: cfg.root_label.clone(),
        entries,
    })
}

fn collect_files_sorted(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), AssetDbError> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|err| AssetDbError::Io {
            path: dir.to_path_buf(),
            detail: err.to_string(),
        })?
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|err| AssetDbError::Io {
            path: dir.to_path_buf(),
            detail: err.to_string(),
        })?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git" || name_str == "target" || name_str == ".idea" {
            continue;
        }
        let path = entry.path();
        let ftype = entry.file_type().map_err(|err| AssetDbError::Io {
            path: path.clone(),
            detail: err.to_string(),
        })?;
        if ftype.is_dir() {
            collect_files_sorted(root, &path, out)?;
        } else if ftype.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if let Ok(norm) = normalize_logical_path(&rel) {
                out.push((norm, path));
            }
        }
    }
    Ok(())
}

fn process_file(
    logical_path: &str,
    abs_path: &Path,
    chunk_size: u64,
    compute_hash: bool,
) -> Result<AssetManifestEntry, AssetDbError> {
    let metadata = fs::metadata(abs_path).map_err(|err| AssetDbError::Io {
        path: abs_path.to_path_buf(),
        detail: err.to_string(),
    })?;
    let size_bytes = metadata.len();
    let kind = classify_asset_kind(logical_path);

    let (content_blake3, chunks) = if compute_hash {
        stream_hash_and_chunks(abs_path, chunk_size)?
    } else {
        (String::new(), Vec::new())
    };

    let (metrics, dependencies) = extract_metadata_and_deps(logical_path, abs_path, kind);
    let mut tags = BTreeSet::new();
    tags.insert(format!("kind:{}", kind.as_tag()));
    if let Some((first_dir, _)) = logical_path.split_once('/') {
        tags.insert(format!("dir:{first_dir}"));
    }
    if metrics.has_collision {
        tags.insert("has_collision".to_owned());
    }
    if metrics.bone_count.unwrap_or(0) > 0 {
        tags.insert("has_skeleton".to_owned());
    }
    if metrics.vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        tags.insert("high_vram".to_owned());
    }

    Ok(AssetManifestEntry {
        guid: AssetGuid::from_logical_path(logical_path),
        logical_path: logical_path.to_owned(),
        kind,
        size_bytes,
        content_blake3,
        chunks,
        tags: tags.into_iter().collect(),
        dependencies,
        metrics,
    })
}

fn stream_hash_and_chunks(
    path: &Path,
    chunk_size: u64,
) -> Result<(String, Vec<CasChunkSpec>), AssetDbError> {
    let file = File::open(path).map_err(|err| AssetDbError::Io {
        path: path.to_path_buf(),
        detail: err.to_string(),
    })?;
    let mut reader = BufReader::with_capacity(STREAM_BUF_LEN, file);
    let mut full_hasher = blake3::Hasher::new();
    let mut chunk_hasher = blake3::Hasher::new();
    let mut chunks = Vec::new();
    let mut buf = [0u8; STREAM_BUF_LEN];
    let mut offset = 0u64;
    let mut chunk_offset = 0u64;
    let mut chunk_written = 0u64;
    let mut chunk_index = 0u32;

    loop {
        let read_n = reader.read(&mut buf).map_err(|err| AssetDbError::Io {
            path: path.to_path_buf(),
            detail: err.to_string(),
        })?;
        if read_n == 0 {
            break;
        }
        let mut cursor = 0usize;
        while cursor < read_n {
            let remaining_in_chunk = (chunk_size - chunk_written) as usize;
            let take = (read_n - cursor).min(remaining_in_chunk);
            let slice = &buf[cursor..cursor + take];
            full_hasher.update(slice);
            chunk_hasher.update(slice);
            cursor += take;
            offset += take as u64;
            chunk_written += take as u64;

            if chunk_written == chunk_size {
                chunks.push(CasChunkSpec {
                    chunk_index,
                    offset: chunk_offset,
                    size_bytes: chunk_written,
                    blake3_hex: chunk_hasher.finalize().to_hex().to_string(),
                    compression: CacheCompression::None,
                });
                chunk_hasher.reset();
                chunk_index += 1;
                chunk_offset = offset;
                chunk_written = 0;
            }
        }
    }

    if chunk_written > 0 {
        chunks.push(CasChunkSpec {
            chunk_index,
            offset: chunk_offset,
            size_bytes: chunk_written,
            blake3_hex: chunk_hasher.finalize().to_hex().to_string(),
            compression: CacheCompression::None,
        });
    }

    Ok((full_hasher.finalize().to_hex().to_string(), chunks))
}

fn classify_asset_kind(logical_path: &str) -> AssetKind {
    let ext = logical_path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "gltf" | "glb" => AssetKind::Mesh,
        "model" => AssetKind::Model,
        "matinst" => AssetKind::MaterialInstance,
        "dds" | "png" | "jpg" | "jpeg" | "tga" | "ktx2" => AssetKind::Texture,
        "slang" | "glsl" | "comp" | "vert" | "frag" | "spirv" | "spv" => AssetKind::Shader,
        "scene" => AssetKind::Scene,
        "data" | "json" | "toml" => AssetKind::GameData,
        "bank" => AssetKind::AudioBank,
        "wav" | "ogg" | "opus" | "scd" => AssetKind::AudioSource,
        "fx" | "effect" => AssetKind::Effect,
        "ttf" | "otf" => AssetKind::Font,
        _ => AssetKind::Other,
    }
}
