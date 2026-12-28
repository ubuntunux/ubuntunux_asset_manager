use crate::anim::{AnimClipData, AnimEventMarker, SkeletonData};
use crate::asset_layer::AssetLayerManifest;
use crate::command::{CommandReceipt, EngineCommand};
use crate::cooking::{
    AudioCookReport, HotReloadEvent, HybridAudioBankSpec, OrmPackSpec, TemporalFilmstripReport,
    TextureCookReport,
};
use crate::diagnostic::Diagnostic;
use crate::frame_packet::{LookDevPostFxSettings, RenderFramePacket, Sprite2dDrawCmd, TileChunk2d};
use crate::manifest::{
    AssetManifest, DataOnlyLimits, ImpactDryRunReport, ManifestRollbackRecord, SignedAssetManifest,
};
use crate::query::{EngineQuery, QueryResponse};
use crate::telemetry::{FlightRecorderEntry, OffscreenRenderTelemetry, ScreenSpaceEntityBbox};
use crate::tuning::TuningParamDescriptor;
use schemars::schema_for;
use std::collections::BTreeMap;

/// Generates JSON Schemas for all public protocol and data-boundary types.
/// Ordered canonically by schema name.
pub fn dump_all_schemas() -> BTreeMap<String, serde_json::Value> {
    let mut schemas = BTreeMap::new();
    let insert = |map: &mut BTreeMap<String, serde_json::Value>,
                  name: &str,
                  schema: schemars::Schema| {
        let value = serde_json::to_value(schema).expect("schemars::Schema must serialize to JSON");
        map.insert(name.to_owned(), value);
    };

    insert(
        &mut schemas,
        "AssetLayerManifest",
        schema_for!(AssetLayerManifest),
    );
    insert(&mut schemas, "AssetManifest", schema_for!(AssetManifest));
    insert(
        &mut schemas,
        "AudioCookReport",
        schema_for!(AudioCookReport),
    );
    insert(&mut schemas, "EngineCommand", schema_for!(EngineCommand));
    insert(&mut schemas, "CommandReceipt", schema_for!(CommandReceipt));
    insert(&mut schemas, "DataOnlyLimits", schema_for!(DataOnlyLimits));
    insert(&mut schemas, "EngineQuery", schema_for!(EngineQuery));
    insert(&mut schemas, "QueryResponse", schema_for!(QueryResponse));
    insert(&mut schemas, "Diagnostic", schema_for!(Diagnostic));
    insert(&mut schemas, "HotReloadEvent", schema_for!(HotReloadEvent));
    insert(
        &mut schemas,
        "HybridAudioBankSpec",
        schema_for!(HybridAudioBankSpec),
    );
    insert(
        &mut schemas,
        "ImpactDryRunReport",
        schema_for!(ImpactDryRunReport),
    );
    insert(
        &mut schemas,
        "ManifestRollbackRecord",
        schema_for!(ManifestRollbackRecord),
    );
    insert(&mut schemas, "OrmPackSpec", schema_for!(OrmPackSpec));
    insert(
        &mut schemas,
        "SignedAssetManifest",
        schema_for!(SignedAssetManifest),
    );
    insert(
        &mut schemas,
        "TemporalFilmstripReport",
        schema_for!(TemporalFilmstripReport),
    );
    insert(
        &mut schemas,
        "TextureCookReport",
        schema_for!(TextureCookReport),
    );
    insert(
        &mut schemas,
        "TuningParamDescriptor",
        schema_for!(TuningParamDescriptor),
    );
    insert(
        &mut schemas,
        "RenderFramePacket",
        schema_for!(RenderFramePacket),
    );
    insert(
        &mut schemas,
        "ScreenSpaceEntityBbox",
        schema_for!(ScreenSpaceEntityBbox),
    );
    insert(
        &mut schemas,
        "OffscreenRenderTelemetry",
        schema_for!(OffscreenRenderTelemetry),
    );
    insert(
        &mut schemas,
        "FlightRecorderEntry",
        schema_for!(FlightRecorderEntry),
    );
    insert(
        &mut schemas,
        "LookDevPostFxSettings",
        schema_for!(LookDevPostFxSettings),
    );
    insert(
        &mut schemas,
        "Sprite2dDrawCmd",
        schema_for!(Sprite2dDrawCmd),
    );
    insert(&mut schemas, "TileChunk2d", schema_for!(TileChunk2d));
    insert(&mut schemas, "SkeletonData", schema_for!(SkeletonData));
    insert(&mut schemas, "AnimClipData", schema_for!(AnimClipData));
    insert(
        &mut schemas,
        "AnimEventMarker",
        schema_for!(AnimEventMarker),
    );
    schemas
}
