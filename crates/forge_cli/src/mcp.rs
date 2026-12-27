//! Stdio JSON-RPC 2.0 MCP server for `forge_cli` (8 language-agnostic asset tools).

use crate::{IngestOptions, parse_format, parse_stage, parse_usage, run_ingest_raw};
use anyhow::{Context, Result};
use core_schema::{AssetManifest, SignedAssetManifest};
use engine_pipeline::asset_db::{AssetDb, ManifestHistoryStore, ScanConfig, scan_directory};
use engine_pipeline::cook_audio::cook_hybrid_bank_file;
use engine_pipeline::cook_shd::{cook_shader_to_disk, verify_dual_frontend_shaders};
use engine_pipeline::cook_tex::{cook_orm_pack_file, cook_png_file};
use serde_json::{Value, json};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

pub fn run_mcp(call_tool: Option<String>, args_json: Option<String>) -> Result<()> {
    if let Some(tool_name) = call_tool {
        let args: Value = match args_json {
            Some(raw) => serde_json::from_str(&raw).context("invalid --args-json")?,
            None => json!({}),
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&dispatch(&tool_name, &args)?)?
        );
        return Ok(());
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                write_rpc(
                    &mut out,
                    json!({ "jsonrpc": "2.0", "id": Value::Null, "error": { "code": -32700, "message": err.to_string() } }),
                )?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        if method.starts_with("notifications/") {
            continue;
        }
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "ubuntunux-asset-forge", "version": "1.0.0" }
                }
            }),
            "tools/list" => {
                json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": tool_defs() } })
            }
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match dispatch(name, &args) {
                    Ok(payload) => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "content": [{ "type": "text", "text": serde_json::to_string(&payload)? }], "isError": false }
                    }),
                    Err(err) => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "content": [{ "type": "text", "text": err.to_string() }], "isError": true }
                    }),
                }
            }
            other => json!({
                "jsonrpc": "2.0", "id": id,
                "error": { "code": -32601, "message": format!("unknown method '{other}'") }
            }),
        };
        write_rpc(&mut out, resp)?;
    }
    Ok(())
}

fn write_rpc(out: &mut impl Write, val: Value) -> Result<()> {
    serde_json::to_writer(&mut *out, &val)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn tool_defs() -> Value {
    json!([
        { "name": "asset.search", "description": "Search indexed assets by query or tags." },
        { "name": "asset.impact_dry_run", "description": "Multi-hop reverse dependency DAG impact." },
        { "name": "asset.rollback", "description": "List or roll back manifest revisions." },
        { "name": "texture.inspect_and_cook", "description": "PBR audit, optional ORM pack, and DX10 DDS cook." },
        { "name": "audio.analyze_and_cook", "description": "Hybrid Foley + SuperCollider .scd NRT cook." },
        { "name": "shader.verify", "description": "Dual-frontend Slang + GLSL compilation & spirq check." },
        { "name": "shader.cook", "description": "Emit portable <shader>.spv + <shader>.reflect.json." },
        { "name": "mesh.ingest_raw", "description": "Blender normalize + optional .blend save + pluggable 4-view sheet." }
    ])
}

fn dispatch(name: &str, args: &Value) -> Result<Value> {
    match name {
        "asset.search" => {
            let root = PathBuf::from(req_str(args, "root")?);
            let query = args.get("query").and_then(Value::as_str).unwrap_or("");
            let manifest = scan_directory(&root, &ScanConfig::new("assets"))?;
            let matches: Vec<_> = manifest
                .entries
                .values()
                .filter(|e| query.is_empty() || e.logical_path.contains(query))
                .map(|e| json!({ "logical_path": e.logical_path, "kind": e.kind, "size_bytes": e.size_bytes }))
                .collect();
            Ok(json!({ "count": matches.len(), "matches": matches }))
        }
        "asset.impact_dry_run" => {
            let raw = fs::read_to_string(req_str(args, "manifest")?)?;
            let m: AssetManifest = serde_json::from_str::<SignedAssetManifest>(&raw)
                .map(|s| s.manifest)
                .or_else(|_| serde_json::from_str::<AssetManifest>(&raw))?;
            let targets: Vec<String> = args
                .get("targets")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            Ok(serde_json::to_value(
                AssetDb::from_manifest(m).impact_dry_run(&targets),
            )?)
        }
        "asset.rollback" => {
            let store = ManifestHistoryStore::open(Path::new(req_str(args, "history_dir")?));
            match req_str(args, "action")? {
                "list" => Ok(serde_json::to_value(store.list_revisions()?)?),
                "rollback" => {
                    let rev = args
                        .get("revision")
                        .and_then(Value::as_u64)
                        .context("missing 'revision'")?;
                    let restored = store.rollback_to(rev)?;
                    Ok(
                        json!({ "restored_revision": restored.manifest_revision, "entry_count": restored.entries.len() }),
                    )
                }
                other => anyhow::bail!("unknown rollback action '{other}'"),
            }
        }
        "texture.inspect_and_cook" => {
            let src = PathBuf::from(req_str(args, "source_path")?);
            let dst = PathBuf::from(req_str(args, "out_dds")?);
            let fmt = parse_format(args.get("format").and_then(Value::as_str).unwrap_or("auto"))?;
            let srgb = args.get("srgb").and_then(Value::as_bool).unwrap_or(false);
            let rep = if src.to_string_lossy().ends_with(".pack.json") {
                cook_orm_pack_file(&src, &dst, fmt)?
            } else {
                cook_png_file(
                    &src,
                    &dst,
                    parse_usage(
                        args.get("usage")
                            .and_then(Value::as_str)
                            .unwrap_or("albedo"),
                    )?,
                    fmt,
                    srgb,
                )?
            };
            Ok(serde_json::to_value(rep)?)
        }
        "audio.analyze_and_cook" => {
            let rep = cook_hybrid_bank_file(
                Path::new(req_str(args, "bank_spec_path")?),
                Path::new(req_str(args, "out_dir")?),
            )?;
            Ok(serde_json::to_value(rep)?)
        }
        "shader.verify" => {
            let dir = args
                .get("shaders_dir")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders"));
            Ok(serde_json::to_value(verify_dual_frontend_shaders(&dir)?)?)
        }
        "shader.cook" => {
            let src = PathBuf::from(req_str(args, "source_path")?);
            let spv = PathBuf::from(req_str(args, "out_spv")?);
            let refl = PathBuf::from(req_str(args, "out_reflect_json")?);
            let stage = parse_stage(args.get("stage").and_then(Value::as_str))?;
            let entry = args.get("entry_point").and_then(Value::as_str);
            let inc_bufs: Vec<PathBuf> = args
                .get("include_dirs")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(PathBuf::from)
                        .collect()
                })
                .unwrap_or_default();
            let inc_refs: Vec<&Path> = inc_bufs.iter().map(PathBuf::as_path).collect();
            Ok(serde_json::to_value(cook_shader_to_disk(
                &src, stage, entry, &inc_refs, &spv, &refl,
            )?)?)
        }
        "mesh.ingest_raw" => run_ingest_raw(IngestOptions {
            input: PathBuf::from(req_str(args, "input_path")?),
            out_gltf: PathBuf::from(req_str(args, "out_gltf")?),
            out_sheet_png: PathBuf::from(req_str(args, "out_sheet_png")?),
            target_height_m: args
                .get("target_height_m")
                .and_then(Value::as_f64)
                .unwrap_or(1.75) as f32,
            max_triangles: args
                .get("max_triangles")
                .and_then(Value::as_u64)
                .unwrap_or(12000) as u32,
            save_blend: args
                .get("save_blend")
                .and_then(Value::as_str)
                .map(PathBuf::from),
            preview_mode: args
                .get("preview_mode")
                .and_then(Value::as_str)
                .unwrap_or("blender")
                .to_owned(),
            preview_cmd: args
                .get("preview_cmd")
                .and_then(Value::as_str)
                .map(str::to_owned),
            skip_blender: args
                .get("skip_blender")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        other => anyhow::bail!("unknown MCP tool '{other}'"),
    }
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("missing string argument '{key}'"))
}
