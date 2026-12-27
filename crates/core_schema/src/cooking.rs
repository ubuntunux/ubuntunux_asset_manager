use crate::diagnostic::Diagnostic;
use crate::telemetry::ScreenSpaceEntityBbox;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Target GPU compression format for `engine_pipeline::cook_tex`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextureCookFormat {
    #[default]
    Auto,
    Bc1,
    Bc3,
    Bc4,
    Bc5,
    Bc7,
    Rgba8,
}

/// Semantic PBR usage controlling physical-range auditing and default compression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TextureUsage {
    #[default]
    Albedo,
    Normal,
    Orm,
    Mask,
    Ui,
}

/// Channel-packing recipe (`*.pack.json`) combining AO, Roughness, and Metallic maps into ORM RGBA8.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OrmPackSpec {
    pub ao_path: Option<String>,
    pub roughness_path: Option<String>,
    pub metallic_path: Option<String>,
    pub default_ao: Option<u8>,
    pub default_roughness: Option<u8>,
    pub default_metallic: Option<u8>,
}

/// Quantitative physical-range audit for PBR textures.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PbrAuditReport {
    pub usage: TextureUsage,
    pub width: u32,
    pub height: u32,
    pub min_luma: f32,
    pub max_luma: f32,
    pub mean_luma: f32,
    pub dark_outlier_ratio: f32,
    pub bright_outlier_ratio: f32,
    pub invalid_normal_ratio: f32,
    pub inverted_z_ratio: f32,
    pub diagnostics: Vec<Diagnostic>,
}

/// Output summary produced by cooking a texture or ORM pack to Mip-Tail-First DDS (`ADR-010`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TextureCookReport {
    pub source_path: String,
    pub out_dds_path: String,
    pub mip_tail_dds_path: String,
    pub usage: TextureUsage,
    pub requested_format: TextureCookFormat,
    pub effective_format: TextureCookFormat,
    pub srgb: bool,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub mip_tail_first_level: u32,
    pub mip_tail_width: u32,
    pub mip_tail_height: u32,
    pub mip_tail_bytes: u64,
    pub vram_before_bytes: u64,
    pub vram_after_bytes: u64,
    pub vram_savings_ratio: f32,
    pub audit: PbrAuditReport,
}

/// Audio layer source category for hybrid `.bank` synthesis (`ADR-003`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioLayerKind {
    #[default]
    TransientFoley,
    SuperColliderNrt,
}

/// Single audio layer entry inside a [`HybridAudioBankSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioLayerSpec {
    pub kind: AudioLayerKind,
    /// Relative path to `.wav`/`.ogg` (for Foley) or `.scd` recipe (for SuperCollider NRT).
    pub source_path: String,
    #[serde(default)]
    pub gain_db: f32,
    #[serde(default)]
    pub offset_ms: f32,
    /// Optional JSON parameters passed to SuperCollider NRT via `SC_PARAMS_JSON`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

/// Hybrid audio bank recipe combining recorded/procedural Foley with SuperCollider `.scd` NRT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HybridAudioBankSpec {
    pub bank_id: String,
    pub looping: bool,
    pub target_lufs: f32,
    pub true_peak_ceiling_dbtp: f32,
    /// Optional acoustic critic category (`ambient`, `creature`, `vocal`, `sfx`, `ui`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    pub layers: Vec<AudioLayerSpec>,
}

/// Measured acoustic telemetry for an audio buffer (`Phase 1-B`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioTelemetryReport {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_sec: f32,
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub rms_dbfs: f32,
    pub crest_factor_db: f32,
    pub dc_offset: f32,
    pub low_band_ratio: f32,
    pub mid_band_ratio: f32,
    pub high_band_ratio: f32,
    pub loop_zero_crossing_error: f32,
    pub diagnostics: Vec<Diagnostic>,
}

/// Output summary produced by cooking a [`HybridAudioBankSpec`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AudioCookReport {
    pub bank_id: String,
    pub cooked_ogg_path: String,
    pub cooked_bank_path: String,
    pub layer_count: usize,
    pub gain_applied_db: f32,
    pub before: AudioTelemetryReport,
    pub after: AudioTelemetryReport,
    pub waveform_peaks: Vec<f32>,
}

/// Live asset reload notification sent from `engine_runtime::watcher` via `HotReloadBridge`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HotReloadEvent {
    pub sequence: u64,
    pub logical_path: String,
    pub extension: String,
    pub content_blake3: String,
    pub absolute_path: String,
}

/// Debug AOV visualization mode applied during `capture-filmstrip` (`ADR-011`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AovDebugMode {
    #[default]
    Lit,
    Depth,
    EntityIdMask,
    WireframeBbox,
}

/// Per-tile metadata stamped onto a `3×4` `TemporalFilmstrip` contact sheet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FilmstripTileMeta {
    pub tile_index: u32,
    pub row: u32,
    pub col: u32,
    pub tick: u64,
    pub input_label: String,
    pub speed_mps: f32,
    pub entity_bboxes: Vec<ScreenSpaceEntityBbox>,
}

/// Summary report emitted alongside a `TemporalFilmstrip` PNG (`ADR-011`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TemporalFilmstripReport {
    pub cols: u32,
    pub rows: u32,
    pub sheet_width: u32,
    pub sheet_height: u32,
    pub aov_mode: AovDebugMode,
    pub out_png: String,
    pub validation_error_count: u32,
    pub validation_warning_count: u32,
    pub tiles: Vec<FilmstripTileMeta>,
}
