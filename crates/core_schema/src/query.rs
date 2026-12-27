use crate::diagnostic::Diagnostic;
use crate::frame_packet::RenderFramePacket;
use core_ids::{AssetGuid, EntityId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Unified read-only query shared by CLI, editor, tests, and AI MCP clients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "query", rename_all = "snake_case")]
pub enum EngineQuery {
    WorldSummary,
    ListEntities,
    InspectEntity { entity: EntityId },
    GetTuningParams { group: Option<String> },
    CaptureFramePacket { alpha: f32 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorldSummaryData {
    pub tick: u64,
    pub fixed_dt_sec: f32,
    pub seed: u64,
    pub entity_count: usize,
    pub active_scene: Option<AssetGuid>,
    pub state_hash_blake3: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EntitySnapshotDto {
    pub entity: EntityId,
    pub components: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "response", rename_all = "snake_case")]
pub enum QueryResponse {
    WorldSummary(WorldSummaryData),
    EntityList {
        entities: Vec<EntityId>,
    },
    EntitySnapshot(EntitySnapshotDto),
    TuningParams {
        groups: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    },
    FramePacket(Box<RenderFramePacket>),
    Error {
        diagnostic: Diagnostic,
    },
}
