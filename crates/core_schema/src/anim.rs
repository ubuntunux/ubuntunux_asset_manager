//! Additive-Only skeletal animation data-transfer schemas (`Phase 8-A`).

use core_math::Transform;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Bone hierarchy entry exported from glTF `skins[0]` (LH Y-Up, similarity-converted).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoneDefDto {
    pub name: String,
    pub parent_index: Option<usize>,
    pub rest_local: Transform,
    pub inverse_bind: [[f32; 4]; 4],
    pub is_upper_body: bool,
}

/// Complete skeleton asset descriptor (`<= 65` bones for GPU palette compatibility).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkeletonData {
    #[serde(default = "default_schema_v2")]
    pub schema_version: u32,
    pub name: String,
    pub bones: Vec<BoneDefDto>,
}

/// Per-bone TRS keyframe channel inside an [`AnimClipData`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimChannelDto {
    pub bone_name: String,
    #[serde(default)]
    pub times_sec: Vec<f32>,
    #[serde(default)]
    pub translations: Vec<[f32; 3]>,
    #[serde(default)]
    pub rotations_xyzw: Vec<[f32; 4]>,
    #[serde(default)]
    pub scales: Vec<[f32; 3]>,
}

/// Timeline event marker (instant when `duration_sec == 0.0`, ranged when `duration_sec > 0.0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimEventMarker {
    pub name: String,
    pub tag: String,
    pub time_sec: f32,
    #[serde(default)]
    pub duration_sec: f32,
}

/// Shared or embedded animation clip decoded from glTF (+ optional `.anim.json` sidecar).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnimClipData {
    #[serde(default = "default_schema_v2")]
    pub schema_version: u32,
    pub clip_id: String,
    pub duration_sec: f32,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default = "default_true")]
    pub looping: bool,
    #[serde(default)]
    pub root_bone: Option<String>,
    #[serde(default)]
    pub channels: Vec<AnimChannelDto>,
    #[serde(default)]
    pub markers: Vec<AnimEventMarker>,
}

fn default_schema_v2() -> u32 {
    2
}

fn default_fps() -> f32 {
    60.0
}

fn default_true() -> bool {
    true
}
