//! Standalone, zero-runtime-dependency CLI for the language-agnostic asset factory
//! (`ubuntunux_asset_manager` contract: shared across Rust, Haskell, and Zig engines).

mod golden;
mod mcp;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use core_schema::{
    AssetManifest, SignedAssetManifest, TextureCookFormat, TextureUsage, dump_all_schemas,
};
use engine_pipeline::asset_db::{
    AssetDb, AssetSigningKeypair, ManifestHistoryStore, ScanConfig, scan_directory, sign_manifest,
};
use engine_pipeline::cook_audio::cook_hybrid_bank_file;
use engine_pipeline::cook_shd::{
    Phase3ShaderSuiteReport, ShaderReflectArtifact, ShaderStage, cook_shader_suite_to_dir,
    cook_shader_to_disk,
};
use engine_pipeline::cook_tex::{cook_orm_pack_file, cook_png_file};
use schemars::schema_for;
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Parser)]
#[command(
    name = "forge_cli",
    about = "Language-agnostic asset cooker, MCP server & golden-fixture verifier (0% Rust runtime deps)"
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Dump JSON Schemas for all portable `core_schema` + `cook_shd` artifacts.
    DumpSpecSchemas {
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Compile Slang/GLSL shader(s) to portable `.spv` + `.reflect.json` sidecar files.
    CookShd {
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long)]
        suite_dir: Option<PathBuf>,
        #[arg(long)]
        out_spv: Option<PathBuf>,
        #[arg(long)]
        out_reflect: Option<PathBuf>,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        stage: Option<String>,
        #[arg(long)]
        entry_point: Option<String>,
        #[arg(long)]
        include_dir: Vec<PathBuf>,
    },
    /// Cook a PNG or `.pack.json` ORM recipe into Mip-Tail-First DX10 `.dds`.
    CookTex {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        out_dds: PathBuf,
        #[arg(long, default_value = "albedo")]
        usage: String,
        #[arg(long, default_value = "auto")]
        format: String,
        #[arg(long)]
        srgb: bool,
        #[arg(long)]
        orm_pack: bool,
    },
    /// Cook a hybrid Foley + SuperCollider `.scd` NRT `.bank` recipe into Ogg + JSON.
    CookAudio {
        #[arg(long)]
        bank_spec: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Asset DB read-only BLAKE3 scan, impact dry-run, and atomic revision rollback.
    AssetDb {
        #[command(subcommand)]
        action: AssetDbCmd,
    },
    /// Normalize a raw mesh via Blender 5.3.1, optionally save `.blend`, and render a pluggable 4-view sheet.
    IngestRaw {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out_gltf: PathBuf,
        #[arg(long)]
        out_sheet_png: PathBuf,
        #[arg(long, default_value_t = 1.75)]
        target_height_m: f32,
        #[arg(long, default_value_t = 12000)]
        max_triangles: u32,
        #[arg(long)]
        save_blend: Option<PathBuf>,
        #[arg(long, default_value = "blender")]
        preview_mode: String,
        #[arg(long)]
        preview_cmd: Option<String>,
        #[arg(long)]
        skip_blender: bool,
    },
    /// Run the stdio JSON-RPC 2.0 MCP server (8 language-agnostic asset tools).
    Mcp {
        #[arg(long)]
        call_tool: Option<String>,
        #[arg(long)]
        args_json: Option<String>,
    },
    /// Generate compact cross-language golden fixtures under `<spec_dir>/golden_fixtures/`.
    GenerateGolden {
        #[arg(long)]
        spec_dir: PathBuf,
    },
    /// Verify all golden fixtures against `expected_golden.json` from Rust.
    VerifyGolden {
        #[arg(long)]
        spec_dir: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum AssetDbCmd {
    Scan {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        out_manifest: Option<PathBuf>,
        #[arg(long)]
        sign_seed_hex: Option<String>,
    },
    Impact {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        targets: String,
    },
    Rollback {
        #[arg(long)]
        history_dir: PathBuf,
        #[arg(long)]
        list: bool,
        #[arg(long)]
        to_revision: Option<u64>,
    },
}

pub fn parse_usage(raw: &str) -> Result<TextureUsage> {
    match raw.to_ascii_lowercase().as_str() {
        "albedo" => Ok(TextureUsage::Albedo),
        "normal" => Ok(TextureUsage::Normal),
        "orm" => Ok(TextureUsage::Orm),
        "mask" => Ok(TextureUsage::Mask),
        "ui" => Ok(TextureUsage::Ui),
        other => anyhow::bail!("unsupported texture usage '{other}'"),
    }
}

pub fn parse_format(raw: &str) -> Result<TextureCookFormat> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(TextureCookFormat::Auto),
        "bc1" => Ok(TextureCookFormat::Bc1),
        "bc3" => Ok(TextureCookFormat::Bc3),
        "bc4" => Ok(TextureCookFormat::Bc4),
        "bc5" => Ok(TextureCookFormat::Bc5),
        "bc7" => Ok(TextureCookFormat::Bc7),
        "rgba8" => Ok(TextureCookFormat::Rgba8),
        other => anyhow::bail!("unsupported texture format '{other}'"),
    }
}

pub fn parse_stage(raw: Option<&str>) -> Result<Option<ShaderStage>> {
    match raw {
        Some("vertex") | Some("vert") => Ok(Some(ShaderStage::Vertex)),
        Some("fragment") | Some("frag") => Ok(Some(ShaderStage::Fragment)),
        Some("compute") | Some("comp") => Ok(Some(ShaderStage::Compute)),
        Some(other) => anyhow::bail!("unsupported shader stage '{other}'"),
        None => Ok(None),
    }
}

pub fn find_addon_parent() -> PathBuf {
    let candidates = [
        PathBuf::from("ubuntunux_asset_manager"),
        PathBuf::from("."),
        PathBuf::from("ubuntunux-engine"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."),
    ];
    for cand in candidates {
        if cand.join("blender_addon_v2").is_dir() {
            return cand.canonicalize().unwrap_or(cand);
        }
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    fallback.canonicalize().unwrap_or(fallback)
}

fn blender_bin() -> PathBuf {
    let snap = PathBuf::from("/snap/bin/blender");
    if snap.is_file() {
        snap
    } else {
        PathBuf::from("blender")
    }
}

pub struct IngestOptions {
    pub input: PathBuf,
    pub out_gltf: PathBuf,
    pub out_sheet_png: PathBuf,
    pub target_height_m: f32,
    pub max_triangles: u32,
    pub save_blend: Option<PathBuf>,
    pub preview_mode: String,
    pub preview_cmd: Option<String>,
    pub skip_blender: bool,
}

pub fn run_ingest_raw(opts: IngestOptions) -> Result<Value> {
    if let Some(p) = opts.out_gltf.parent() {
        fs::create_dir_all(p)?;
    }
    if let Some(p) = opts.out_sheet_png.parent() {
        fs::create_dir_all(p)?;
    }
    let addon_root = find_addon_parent();
    let blender_report = if opts.skip_blender {
        json!({ "skipped": true })
    } else {
        let save_arg = match &opts.save_blend {
            Some(bp) => format!("{:?}", bp.display().to_string()),
            None => "None".to_owned(),
        };
        let py = format!(
            "import sys, json; sys.path.insert(0, {:?}); from blender_addon_v2.ingest_raw import ingest_raw_mesh; res = ingest_raw_mesh({:?}, {:?}, {}, {}, {}); print('INGEST_JSON:' + json.dumps(res))",
            addon_root.display().to_string(),
            opts.input.display().to_string(),
            opts.out_gltf.display().to_string(),
            opts.target_height_m,
            opts.max_triangles,
            save_arg,
        );
        let out = Command::new(blender_bin())
            .args(["--background", "--python-expr", &py])
            .output()
            .context("failed to invoke blender")?;
        if !out.status.success() {
            anyhow::bail!(
                "blender ingest_raw failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("INGEST_JSON:"))
            .context("missing INGEST_JSON marker from blender")?;
        serde_json::from_str::<Value>(line)?
    };

    let preview_report = match opts.preview_mode.as_str() {
        "skip" => json!({ "skipped": true }),
        "external" => {
            let tmpl = opts
                .preview_cmd
                .context("--preview-cmd is required for --preview-mode external")?;
            let rendered = tmpl
                .replace("{gltf}", &opts.out_gltf.display().to_string())
                .replace("{out_png}", &opts.out_sheet_png.display().to_string());
            let status = Command::new("sh").args(["-c", &rendered]).status()?;
            if !status.success() {
                anyhow::bail!("external preview command failed: {rendered}");
            }
            json!({ "renderer": "external", "command": rendered })
        }
        _ => {
            let py = format!(
                "import sys, json; sys.path.insert(0, {:?}); from blender_addon_v2.preview_turnaround import render_turnaround_sheet_from_gltf; res = render_turnaround_sheet_from_gltf({:?}, {:?}, {}); print('PREVIEW_JSON:' + json.dumps(res))",
                addon_root.display().to_string(),
                opts.out_gltf.display().to_string(),
                opts.out_sheet_png.display().to_string(),
                opts.target_height_m,
            );
            let out = Command::new("python3")
                .args(["-c", &py])
                .output()
                .context("failed to invoke python3 turnaround preview")?;
            if !out.status.success() {
                anyhow::bail!(
                    "turnaround preview failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            let stdout = String::from_utf8_lossy(&out.stdout);
            let line = stdout
                .lines()
                .find_map(|l| l.strip_prefix("PREVIEW_JSON:"))
                .context("missing PREVIEW_JSON marker")?;
            serde_json::from_str::<Value>(line)?
        }
    };

    Ok(json!({
        "blender": blender_report,
        "preview": preview_report,
    }))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Cmd::DumpSpecSchemas { out_dir } => {
            fs::create_dir_all(&out_dir)?;
            let mut schemas = dump_all_schemas();
            schemas.insert(
                "ShaderReflectArtifact".to_owned(),
                serde_json::to_value(schema_for!(ShaderReflectArtifact))?,
            );
            schemas.insert(
                "Phase3ShaderSuiteReport".to_owned(),
                serde_json::to_value(schema_for!(Phase3ShaderSuiteReport))?,
            );
            let mut written = Vec::with_capacity(schemas.len());
            for (name, val) in &schemas {
                let p = out_dir.join(format!("{name}.schema.json"));
                fs::write(&p, serde_json::to_string_pretty(val)? + "\n")?;
                written.push(p.display().to_string());
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "schema_count": written.len(),
                    "out_dir": out_dir.display().to_string(),
                }))?
            );
            Ok(())
        }
        Cmd::CookShd {
            source,
            suite_dir,
            out_spv,
            out_reflect,
            out_dir,
            stage,
            entry_point,
            include_dir,
        } => {
            if let Some(dir) = suite_dir {
                let dst = out_dir.context("--out-dir is required with --suite-dir")?;
                let arts = cook_shader_suite_to_dir(&dir, &dst)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "cooked_count": arts.len(),
                        "out_dir": dst.display().to_string(),
                        "shaders": arts.iter().map(|a| &a.logical_shader_id).collect::<Vec<_>>(),
                    }))?
                );
            } else {
                let src = source.context("pass either --source or --suite-dir")?;
                let spv = out_spv.context("--out-spv is required with --source")?;
                let refl = out_reflect.context("--out-reflect is required with --source")?;
                let inc_refs: Vec<&Path> = include_dir.iter().map(PathBuf::as_path).collect();
                let art = cook_shader_to_disk(
                    &src,
                    parse_stage(stage.as_deref())?,
                    entry_point.as_deref(),
                    &inc_refs,
                    &spv,
                    &refl,
                )?;
                println!("{}", serde_json::to_string_pretty(&art)?);
            }
            Ok(())
        }
        Cmd::CookTex {
            source,
            out_dds,
            usage,
            format,
            srgb,
            orm_pack,
        } => {
            let fmt = parse_format(&format)?;
            let rep = if orm_pack || source.to_string_lossy().ends_with(".pack.json") {
                cook_orm_pack_file(&source, &out_dds, fmt)?
            } else {
                cook_png_file(&source, &out_dds, parse_usage(&usage)?, fmt, srgb)?
            };
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Cmd::CookAudio { bank_spec, out_dir } => {
            let rep = cook_hybrid_bank_file(&bank_spec, &out_dir)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Cmd::AssetDb { action } => run_asset_db(action),
        Cmd::IngestRaw {
            input,
            out_gltf,
            out_sheet_png,
            target_height_m,
            max_triangles,
            save_blend,
            preview_mode,
            preview_cmd,
            skip_blender,
        } => {
            let rep = run_ingest_raw(IngestOptions {
                input,
                out_gltf,
                out_sheet_png,
                target_height_m,
                max_triangles,
                save_blend,
                preview_mode,
                preview_cmd,
                skip_blender,
            })?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        Cmd::Mcp {
            call_tool,
            args_json,
        } => mcp::run_mcp(call_tool, args_json),
        Cmd::GenerateGolden { spec_dir } => golden::generate_golden(&spec_dir),
        Cmd::VerifyGolden { spec_dir } => golden::verify_golden(&spec_dir),
    }
}

fn run_asset_db(action: AssetDbCmd) -> Result<()> {
    match action {
        AssetDbCmd::Scan {
            root,
            out_manifest,
            sign_seed_hex,
        } => {
            let manifest = scan_directory(&root, &ScanConfig::new("assets"))?;
            let broken = AssetDb::from_manifest(manifest.clone()).validate_references();
            if let Some(out) = out_manifest {
                if let Some(p) = out.parent() {
                    fs::create_dir_all(p)?;
                }
                if let Some(seed_hex) = sign_seed_hex {
                    let kp = AssetSigningKeypair::from_seed_hex(&seed_hex)?;
                    let signed = sign_manifest(&manifest, &kp)?;
                    fs::write(&out, serde_json::to_vec_pretty(&signed)?)?;
                } else {
                    fs::write(&out, serde_json::to_vec_pretty(&manifest)?)?;
                }
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "entry_count": manifest.entries.len(),
                    "broken_references": broken.len(),
                }))?
            );
            Ok(())
        }
        AssetDbCmd::Impact { manifest, targets } => {
            let raw = fs::read_to_string(&manifest)?;
            let m: AssetManifest = serde_json::from_str::<SignedAssetManifest>(&raw)
                .map(|s| s.manifest)
                .or_else(|_| serde_json::from_str::<AssetManifest>(&raw))?;
            let list: Vec<String> = targets
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            let rep = AssetDb::from_manifest(m).impact_dry_run(&list);
            println!("{}", serde_json::to_string_pretty(&rep)?);
            Ok(())
        }
        AssetDbCmd::Rollback {
            history_dir,
            list,
            to_revision,
        } => {
            let store = ManifestHistoryStore::open(&history_dir);
            if list || to_revision.is_none() {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&store.list_revisions()?)?
                );
            } else if let Some(rev) = to_revision {
                let restored = store.rollback_to(rev)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "restored_revision": restored.manifest_revision,
                        "entry_count": restored.entries.len(),
                    }))?
                );
            }
            Ok(())
        }
    }
}
