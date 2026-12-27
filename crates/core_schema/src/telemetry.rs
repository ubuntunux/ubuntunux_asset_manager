use core_ids::{AssetGuid, EntityId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 2D screen-space bounding box mapped back to its source `EntityId` (`ADR-011`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScreenSpaceEntityBbox {
    pub entity: EntityId,
    pub mesh: AssetGuid,
    pub material: AssetGuid,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
    pub visible: bool,
}

/// GPU timing entry for a single profiled render pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuPassTimingReport {
    pub name: String,
    pub gpu_ms: f64,
}

/// Quantitative telemetry emitted by headless/offscreen Vulkan 1.3 rendering (`ADR-011`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OffscreenRenderTelemetry {
    pub width: u32,
    pub height: u32,
    pub device_name: String,
    pub validation_enabled: bool,
    pub validation_error_count: u32,
    pub validation_warning_count: u32,
    pub total_gpu_ms: f64,
    pub passes: Vec<GpuPassTimingReport>,
    pub draw_count: usize,
    pub triangle_count: u64,
    pub entity_bboxes: Vec<ScreenSpaceEntityBbox>,
}

/// Structured causal event recorded by the `FlightRecorder` ring buffer (`ADR-011`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlightRecorderEventKind {
    TickAdvanced {
        entity_count: usize,
    },
    CommandApplied {
        command_index: usize,
        command_kind: String,
        applied: bool,
        spawned_entity: Option<EntityId>,
    },
    EntitySpawned {
        entity: EntityId,
        name: String,
    },
    EntityDespawned {
        entity: EntityId,
    },
    Custom {
        category: String,
        entity: Option<EntityId>,
        payload: serde_json::Value,
    },
}

/// Timestamped entry inside `sim_world::FlightRecorder`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FlightRecorderEntry {
    pub tick: u64,
    pub sequence: u64,
    pub event: FlightRecorderEventKind,
}
