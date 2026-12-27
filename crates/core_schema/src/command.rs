use crate::diagnostic::Diagnostic;
use core_ids::{AssetGuid, EntityId};
use core_math::Transform;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Unified mutation command shared by CLI, editor, tests, console, and AI MCP clients.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum EngineCommand {
    LoadScene {
        scene: AssetGuid,
    },
    SpawnActor {
        name: String,
        archetype: Option<AssetGuid>,
        transform: Transform,
    },
    DespawnActor {
        entity: EntityId,
    },
    SetTransform {
        entity: EntityId,
        transform: Transform,
    },
    PatchComponent {
        entity: EntityId,
        component: String,
        patch: serde_json::Value,
    },
    SetTuningParam {
        group: String,
        key: String,
        value: serde_json::Value,
    },
    HotReloadAsset {
        guid: AssetGuid,
    },
    StepSimulation {
        ticks: u32,
    },
    ResetSimulation {
        seed: Option<u64>,
    },
}

/// Result receipt for executing a single `EngineCommand`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CommandReceipt {
    pub command_index: usize,
    pub applied: bool,
    pub spawned_entity: Option<EntityId>,
    pub diagnostics: Vec<Diagnostic>,
}
