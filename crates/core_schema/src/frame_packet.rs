use core_ids::{AssetGuid, EntityId};
use core_math::{Aabb, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Camera parameters extracted into a `RenderFramePacket`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CameraState {
    #[schemars(with = "[f32; 3]")]
    pub position: Vec3,
    #[schemars(with = "[f32; 3]")]
    pub target: Vec3,
    #[schemars(with = "[f32; 3]")]
    pub up: Vec3,
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
    pub aspect: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 4.0, -10.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            fov_deg: 60.0,
            near: 0.1,
            far: 200_000.0,
            aspect: 16.0 / 9.0,
        }
    }
}

fn default_sun_color() -> [f32; 3] {
    [1.25, 1.18, 1.06]
}
fn default_moon_color() -> [f32; 3] {
    [0.085, 0.105, 0.165]
}
fn default_cloud_coverage() -> f32 {
    0.58
}
fn default_fog_tint() -> [f32; 3] {
    [0.42, 0.62, 0.88]
}
fn default_fog_start_distance() -> f32 {
    35.0
}
fn default_ground_bounce_albedo() -> [f32; 3] {
    [0.46, 0.42, 0.28]
}
fn default_wind_direction() -> [f32; 2] {
    [1.0, 0.0]
}
fn default_wind_strength() -> f32 {
    0.30
}
fn default_wind_speed() -> f32 {
    1.0
}
fn default_moon_phase() -> f32 {
    0.5
}
fn default_eclipse_progress() -> f32 {
    2.0
}

/// High-level environment state (atmosphere, sun/moon, eclipse, weather, ocean, fog).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentFrameState {
    pub time_of_day_hours: f32,
    #[schemars(with = "[f32; 3]")]
    pub sun_direction: Vec3,
    pub sun_intensity: f32,
    pub fog_density: f32,
    pub ocean_enabled: bool,
    pub sea_level_y: f32,
    #[serde(default = "default_sun_color")]
    pub sun_color: [f32; 3],
    #[serde(default = "default_moon_color")]
    pub moon_color: [f32; 3],
    #[serde(default = "default_cloud_coverage")]
    pub cloud_coverage: f32,
    #[serde(default = "default_fog_tint")]
    pub fog_tint: [f32; 3],
    #[serde(default = "default_fog_start_distance")]
    pub fog_start_distance: f32,
    #[serde(default = "default_ground_bounce_albedo")]
    pub ground_bounce_albedo: [f32; 3],
    #[serde(default = "default_wind_direction")]
    pub wind_direction: [f32; 2],
    #[serde(default = "default_wind_strength")]
    pub wind_strength: f32,
    #[serde(default = "default_wind_speed")]
    pub wind_speed: f32,
    #[serde(default)]
    pub wetness: f32,
    #[serde(default)]
    pub rain_intensity: f32,
    #[serde(default = "default_moon_phase")]
    pub moon_phase: f32,
    #[serde(default = "default_eclipse_progress")]
    pub eclipse_progress: f32,
    #[serde(default)]
    pub eclipse_totality: f32,
}

impl Default for EnvironmentFrameState {
    fn default() -> Self {
        Self {
            time_of_day_hours: 10.5,
            sun_direction: Vec3::new(0.45, 0.78, 0.43),
            sun_intensity: 1.0,
            fog_density: 0.0020,
            ocean_enabled: false,
            sea_level_y: 0.0,
            sun_color: default_sun_color(),
            moon_color: default_moon_color(),
            cloud_coverage: default_cloud_coverage(),
            fog_tint: default_fog_tint(),
            fog_start_distance: default_fog_start_distance(),
            ground_bounce_albedo: default_ground_bounce_albedo(),
            wind_direction: default_wind_direction(),
            wind_strength: default_wind_strength(),
            wind_speed: default_wind_speed(),
            wetness: 0.0,
            rain_intensity: 0.0,
            moon_phase: default_moon_phase(),
            eclipse_progress: default_eclipse_progress(),
            eclipse_totality: 0.0,
        }
    }
}

fn identity_matrix() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Immutable per-instance draw submission emitted by `SimWorld`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DrawItem {
    pub entity: EntityId,
    pub mesh: AssetGuid,
    pub material: AssetGuid,
    /// Column-major 4x4 interpolated world transform.
    pub world_matrix: [[f32; 4]; 4],
    /// Column-major 4x4 previous-tick world transform (motion vectors / TAA).
    pub prev_world_matrix: [[f32; 4]; 4],
    /// Column-major 4x4 interpolated transform with camera position subtracted in `f64` on CPU.
    #[serde(default = "identity_matrix")]
    pub camera_relative_matrix: [[f32; 4]; 4],
    /// Column-major 4x4 previous-tick transform with camera position subtracted in `f64` on CPU.
    #[serde(default = "identity_matrix")]
    pub prev_camera_relative_matrix: [[f32; 4]; 4],
    pub world_aabb: Aabb,
    pub skin_offset: Option<u32>,
    pub skin_count: u32,
}

/// Renderer-agnostic 2D UI draw command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UiDrawCmd {
    pub rect_xywh: [f32; 4],
    pub uv_rect: [f32; 4],
    pub color_rgba: [f32; 4],
    pub texture: Option<AssetGuid>,
    pub layer: i32,
}

/// Debug line/sphere/box overlay primitive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DebugPrimitive {
    Line {
        start: [f32; 3],
        end: [f32; 3],
        color_rgba: [f32; 4],
    },
    Aabb {
        aabb: Aabb,
        color_rgba: [f32; 4],
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
        color_rgba: [f32; 4],
    },
}

/// First-class 2D / HD-2D sprite draw command (`ADR-008`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sprite2dDrawCmd {
    pub position_xy: [f32; 2],
    pub size_xy: [f32; 2],
    pub uv_rect: [f32; 4],
    pub color_rgba: [f32; 4],
    pub texture: AssetGuid,
    pub z_layer: i32,
    pub y_sort_key: f32,
    pub pixel_snap: bool,
}

/// First-class 2D tile chunk submitted via `RenderFramePacket` (`ADR-008`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TileChunk2d {
    pub origin_xy: [f32; 2],
    pub tile_size_px: f32,
    pub width: u32,
    pub height: u32,
    pub z_layer: i32,
    pub tileset: AssetGuid,
    pub tile_indices: Vec<u16>,
}

/// Early Look-Dev post-processing controls (`Phase 3`, ACES/auto-exposure/16-bit pixel art/DoF).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LookDevPostFxSettings {
    pub exposure: f32,
    pub auto_exposure_enabled: bool,
    pub min_ev: f32,
    pub max_ev: f32,
    pub pixel_art_16bit: bool,
    pub pixel_scale: u32,
    pub edge_outline_strength: f32,
    pub dof_focus_depth_rev_z: f32,
    pub dof_aperture: f32,
    pub fog_scattering: f32,
}

impl Default for LookDevPostFxSettings {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            auto_exposure_enabled: true,
            min_ev: -2.0,
            max_ev: 3.5,
            pixel_art_16bit: false,
            pixel_scale: 3,
            edge_outline_strength: 0.35,
            dof_focus_depth_rev_z: 0.02,
            dof_aperture: 0.0,
            fog_scattering: 0.25,
        }
    }
}

/// Immutable frame extraction packet decoupling Layer 1 simulation from Layer 2 rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RenderFramePacket {
    pub tick: u64,
    pub alpha: f32,
    pub camera: CameraState,
    pub environment: EnvironmentFrameState,
    pub opaque_draws: Vec<DrawItem>,
    pub transparent_draws: Vec<DrawItem>,
    pub skin_matrices: Vec<[[f32; 4]; 4]>,
    pub ui_primitives: Vec<UiDrawCmd>,
    pub debug_primitives: Vec<DebugPrimitive>,
    #[serde(default)]
    pub sprites_2d: Vec<Sprite2dDrawCmd>,
    #[serde(default)]
    pub tile_chunks_2d: Vec<TileChunk2d>,
    #[serde(default)]
    pub lookdev: LookDevPostFxSettings,
    #[serde(default)]
    pub halton_jitter_px: [f32; 2],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_frame_state_legacy_json_defaults_to_forest_day() {
        let legacy = r#"{
            "time_of_day_hours": 10.5,
            "sun_direction": [0.4, 0.8, 0.3],
            "sun_intensity": 1.0,
            "fog_density": 0.002,
            "ocean_enabled": false,
            "sea_level_y": 0.0
        }"#;
        let env: EnvironmentFrameState = serde_json::from_str(legacy).expect("deserialize legacy");
        assert_eq!(env.sun_color, [1.25, 1.18, 1.06]);
        assert_eq!(env.moon_color, [0.085, 0.105, 0.165]);
        assert_eq!(env.cloud_coverage, 0.58);
        assert_eq!(env.fog_tint, [0.42, 0.62, 0.88]);
        assert_eq!(env.fog_start_distance, 35.0);
        assert_eq!(env.ground_bounce_albedo, [0.46, 0.42, 0.28]);
        assert_eq!(env.wind_direction, [1.0, 0.0]);
        assert_eq!(env.wind_strength, 0.30);
        assert_eq!(env.wind_speed, 1.0);
        assert_eq!(env.wetness, 0.0);
        assert_eq!(env.rain_intensity, 0.0);
        assert_eq!(env.moon_phase, 0.5);
        assert_eq!(env.eclipse_progress, 2.0);
        assert_eq!(env.eclipse_totality, 0.0);
        assert_eq!(CameraState::default().far, 200_000.0);
    }
}
