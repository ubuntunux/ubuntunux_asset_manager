//! Layer 0 protocol and data-boundary schemas shared across simulation,
//! rendering, CLI, tests, and MCP tooling.

mod anim;
mod asset_io;
mod asset_layer;
mod command;
mod cooking;
mod diagnostic;
mod frame_packet;
mod manifest;
mod query;
mod registry;
mod telemetry;
mod tuning;

pub use anim::{AnimChannelDto, AnimClipData, AnimEventMarker, BoneDefDto, SkeletonData};
pub use asset_io::{AssetIoError, InMemoryAssetIo, VirtualAssetIo, normalize_logical_path};
pub use asset_layer::{
    ASSET_LAYER_FILE_NAME, ASSET_LAYER_SCHEMA_VERSION, AssetLayerError, AssetLayerKind,
    AssetLayerManifest, AssetLayerMount, ResolvedLayerMount,
};
pub use command::{CommandReceipt, EngineCommand};
pub use cooking::{
    AovDebugMode, AudioCookReport, AudioLayerKind, AudioLayerSpec, AudioTelemetryReport,
    FilmstripTileMeta, HotReloadEvent, HybridAudioBankSpec, OrmPackSpec, PbrAuditReport,
    TemporalFilmstripReport, TextureCookFormat, TextureCookReport, TextureUsage,
};
pub use diagnostic::{Diagnostic, Severity};
pub use frame_packet::{
    CameraState, DebugPrimitive, DrawItem, EnvironmentFrameState, LookDevPostFxSettings,
    RenderFramePacket, Sprite2dDrawCmd, TileChunk2d, UiDrawCmd,
};
pub use manifest::{
    AssetKind, AssetManifest, AssetManifestEntry, AssetMetrics, BrokenReference, CacheCompression,
    CasChunkSpec, DataOnlyLimits, ImpactDryRunReport, ManifestRollbackRecord, SignedAssetManifest,
};
pub use query::{EngineQuery, EntitySnapshotDto, QueryResponse, WorldSummaryData};
pub use registry::dump_all_schemas;
pub use telemetry::{
    FlightRecorderEntry, FlightRecorderEventKind, GpuPassTimingReport, OffscreenRenderTelemetry,
    ScreenSpaceEntityBbox,
};
pub use tuning::{TuningParamDescriptor, TuningStore};

#[cfg(test)]
mod tests {
    use super::*;
    use core_ids::{AssetGuid, EntityId};
    use core_math::{Aabb, Transform, Vec3};

    #[test]
    fn dump_all_schemas_produces_valid_json_schema_objects() {
        let schemas = dump_all_schemas();
        let expected = [
            "AssetLayerManifest",
            "AssetManifest",
            "AudioCookReport",
            "CommandReceipt",
            "DataOnlyLimits",
            "Diagnostic",
            "EngineCommand",
            "EngineQuery",
            "FlightRecorderEntry",
            "HotReloadEvent",
            "HybridAudioBankSpec",
            "ImpactDryRunReport",
            "LookDevPostFxSettings",
            "ManifestRollbackRecord",
            "OffscreenRenderTelemetry",
            "OrmPackSpec",
            "QueryResponse",
            "RenderFramePacket",
            "ScreenSpaceEntityBbox",
            "SignedAssetManifest",
            "Sprite2dDrawCmd",
            "TemporalFilmstripReport",
            "TextureCookReport",
            "TileChunk2d",
            "TuningParamDescriptor",
        ];
        for key in expected {
            let schema = schemas.get(key).expect("missing expected schema");
            let obj = schema.as_object().expect("schema must be a JSON object");
            assert!(obj.contains_key("$schema"), "{key} missing $schema");
            assert!(obj.contains_key("title"), "{key} missing title");
            assert!(
                obj.contains_key("properties")
                    || obj.contains_key("oneOf")
                    || obj.contains_key("$defs"),
                "{key} has empty schema body"
            );
        }
    }

    #[test]
    fn command_query_and_frame_packet_roundtrip_json() {
        let scene = AssetGuid::from_logical_path("scenes/demo_day.scene");
        let cmds = [
            EngineCommand::LoadScene { scene },
            EngineCommand::SpawnActor {
                name: "hero".to_owned(),
                archetype: Some(scene),
                transform: Transform::from_position(Vec3::new(1.0, 2.0, 3.0)),
            },
            EngineCommand::PatchComponent {
                entity: EntityId::new(0, 1),
                component: "linear_velocity".to_owned(),
                patch: serde_json::json!({"yaw_rate_rad_per_sec": 0.5}),
            },
            EngineCommand::StepSimulation { ticks: 60 },
        ];
        for cmd in &cmds {
            let encoded = serde_json::to_string(cmd).unwrap();
            let decoded: EngineCommand = serde_json::from_str(&encoded).unwrap();
            assert_eq!(&decoded, cmd);
        }

        let query = EngineQuery::CaptureFramePacket { alpha: 0.5 };
        let q_json = serde_json::to_string(&query).unwrap();
        assert_eq!(serde_json::from_str::<EngineQuery>(&q_json).unwrap(), query);

        let packet = RenderFramePacket {
            tick: 10,
            alpha: 0.5,
            camera: CameraState::default(),
            environment: EnvironmentFrameState::default(),
            opaque_draws: vec![DrawItem {
                entity: EntityId::new(0, 1),
                mesh: scene,
                material: scene,
                world_matrix: Transform::IDENTITY.to_cols_array_2d(),
                prev_world_matrix: Transform::IDENTITY.to_cols_array_2d(),
                camera_relative_matrix: Transform::IDENTITY.to_cols_array_2d(),
                prev_camera_relative_matrix: Transform::IDENTITY.to_cols_array_2d(),
                world_aabb: Aabb::UNIT,
                skin_offset: None,
                skin_count: 0,
            }],
            transparent_draws: vec![],
            skin_matrices: vec![],
            ui_primitives: vec![],
            debug_primitives: vec![DebugPrimitive::Aabb {
                aabb: Aabb::UNIT,
                color_rgba: [1.0, 0.0, 0.0, 1.0],
            }],
            sprites_2d: vec![],
            tile_chunks_2d: vec![],
            lookdev: LookDevPostFxSettings::default(),
            halton_jitter_px: [0.0, 0.0],
        };
        let p_json = serde_json::to_string(&packet).unwrap();
        let p_decoded: RenderFramePacket = serde_json::from_str(&p_json).unwrap();
        assert_eq!(p_decoded, packet);
    }

    #[test]
    fn normalize_logical_path_blocks_traversal_and_in_memory_io_works() {
        assert_eq!(
            normalize_logical_path(r"./meshes\props\power_stone.gltf").unwrap(),
            "meshes/props/power_stone.gltf"
        );
        assert_eq!(
            normalize_logical_path("/textures/a.dds").unwrap(),
            "textures/a.dds"
        );
        assert!(normalize_logical_path("../etc/passwd").is_err());
        assert!(normalize_logical_path("meshes/../../secret").is_err());
        assert!(normalize_logical_path("C:/windows/system32").is_err());
        assert!(normalize_logical_path("foo\0bar").is_err());
        assert!(normalize_logical_path("./").is_err());

        let mut io = InMemoryAssetIo::new();
        io.insert("meshes/test.bin", vec![1, 2, 3, 4]).unwrap();
        assert!(io.exists("./meshes\\test.bin"));
        assert!(!io.exists("meshes/missing.bin"));
        assert_eq!(io.read_bytes("meshes/test.bin").unwrap(), vec![1, 2, 3, 4]);

        let limits = DataOnlyLimits::default();
        assert!(limits.validate_path("models/hero.gltf").is_ok());
        assert!(matches!(
            limits.validate_path("scripts/payload.so"),
            Err(AssetIoError::ForbiddenExtension { .. })
        ));
        assert!(matches!(
            limits.validate_path("bin/tool.exe"),
            Err(AssetIoError::ForbiddenExtension { .. })
        ));
        assert!(matches!(
            limits.validate_size("big.dds", limits.max_asset_bytes + 1),
            Err(AssetIoError::SizeLimitExceeded { .. })
        ));
    }
}
