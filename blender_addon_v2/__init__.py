"""ubuntunux-engine Blender 5.3.1 unified 5-domain layer-aware asset exporter (`Phase 4`, `ADR-012`).

Domains:
1. mesh (`GLTF_SEPARATE` `.gltf` + `.bin` + health/rig validation)
2. model (`.model` JSON: dual-slot materials, colliders, `_camera_collision`, dynamic sockets)
3. effect (`.fx` JSON: emitters, emissive curves, audio bank ref)
4. game_scene (`.scene` JSON + simultaneous CPU `.hfield` with cave `hole_mask`)
5. scenario (`.scenario` JSON: timeline, `ControlMode` locks, camera/actor tracks, cues)

Interactive exports are confined to the owning `asset_layer.json` layer via `asset_layer.py`.
"""

bl_info = {
    "name": "ubuntunux-engine Asset Exporter v2",
    "author": "Ubuntunux",
    "version": (2, 1, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > Ubuntunux v2",
    "description": "5-domain deterministic layer-aware exporter, mesh.ingest_raw, and Live-Link client",
    "category": "Import-Export",
}


def register():
    from . import operators

    operators.register()


def unregister():
    from . import operators

    operators.unregister()
