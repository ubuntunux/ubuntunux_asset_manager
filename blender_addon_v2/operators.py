"""High-level `re3d.*` Blender operators and sidebar panel."""

import json

import bpy  # type: ignore

from .asset_layer import AssetLayerError, LayerExportContext
from .export_mesh import export_mesh_gltf, inspect_blend_health, validate_humanoid_rig
from .ingest_raw import ingest_raw_mesh
from .live_link import push_livelink_event


class RE3D_OT_inspect_blend_health(bpy.types.Operator):
    bl_idname = "re3d.inspect_blend_health"
    bl_label = "Inspect Blend Health"

    def execute(self, context):
        res = inspect_blend_health(context.active_object)
        self.report({"INFO" if res["ok"] else "ERROR"}, json.dumps(res))
        return {"FINISHED"}


class RE3D_OT_validate_humanoid_rig(bpy.types.Operator):
    bl_idname = "re3d.validate_humanoid_rig"
    bl_label = "Validate Humanoid Rig"

    def execute(self, context):
        res = validate_humanoid_rig(context.active_object)
        self.report({"INFO" if res["ok"] else "ERROR"}, json.dumps(res))
        return {"FINISHED"}


class RE3D_OT_show_asset_layer(bpy.types.Operator):
    bl_idname = "re3d.show_asset_layer"
    bl_label = "Show Active Asset Layer"

    def execute(self, context):
        blend_path = bpy.data.filepath
        if not blend_path:
            self.report({"ERROR"}, "Save the .blend file inside an asset layer first")
            return {"CANCELLED"}
        try:
            ctx = LayerExportContext.from_path(blend_path)
        except AssetLayerError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        info = {
            "layer_id": ctx.layer.layer_id,
            "kind": ctx.layer.kind,
            "root": str(ctx.layer.root),
            "mounts": ctx.layer.mounts,
            "stack": [l.layer_id for l in ctx.stack],
        }
        self.report({"INFO"}, json.dumps(info))
        return {"FINISHED"}


class RE3D_OT_export_domain(bpy.types.Operator):
    bl_idname = "re3d.export_domain"
    bl_label = "Export Active Mesh (Layer-Pinned glTF)"
    logical_path: bpy.props.StringProperty(
        name="Logical Asset Path",
        default="",
        description="Relative logical path owned by this layer (defaults to assets/meshes/<object>.gltf)",
    )

    def execute(self, context):
        obj = context.active_object
        if obj is None:
            self.report({"ERROR"}, "No active object")
            return {"CANCELLED"}
        blend_path = bpy.data.filepath
        if not blend_path:
            self.report({"ERROR"}, "Save the .blend file inside an asset layer before exporting")
            return {"CANCELLED"}
        target_logical = self.logical_path.strip() or f"assets/meshes/{obj.name}.gltf"
        try:
            ctx = LayerExportContext.from_path(blend_path)
            resolved_out = ctx.export_path(target_logical)
        except (AssetLayerError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        res = export_mesh_gltf(obj, resolved_out)
        res["layer_id"] = ctx.layer.layer_id
        res["logical_path"] = target_logical
        self.report({"INFO"}, json.dumps(res))
        return {"FINISHED"}


class RE3D_OT_ingest_raw(bpy.types.Operator):
    bl_idname = "re3d.ingest_raw"
    bl_label = "Ingest Raw Mesh"
    input_path: bpy.props.StringProperty(name="Input Path", default="")
    out_path: bpy.props.StringProperty(name="Output glTF", default="/tmp/ingested.gltf")
    target_height_m: bpy.props.FloatProperty(name="Target Height (m)", default=1.75)

    def execute(self, context):
        res = ingest_raw_mesh(self.input_path, self.out_path, self.target_height_m)
        self.report({"INFO"}, json.dumps(res))
        return {"FINISHED"}


class RE3D_OT_livelink_push(bpy.types.Operator):
    bl_idname = "re3d.livelink_push"
    bl_label = "Push Active Object via Live-Link"
    host: bpy.props.StringProperty(name="Host", default="127.0.0.1")
    port: bpy.props.IntProperty(name="Port", default=47831)

    def execute(self, context):
        obj = context.active_object
        if obj is None:
            return {"CANCELLED"}
        payload = {
            "kind": "object_transform_update",
            "name": obj.name,
            "position": [float(obj.location.x), float(obj.location.z), float(obj.location.y)],
        }
        ack, ms = push_livelink_event(self.host, self.port, payload)
        self.report({"INFO"}, f"Live-Link ack={ack} ({ms:.2f}ms)")
        return {"FINISHED"}


class VIEW3D_PT_ubuntunux_v2(bpy.types.Panel):
    bl_label = "Ubuntunux Engine v2"
    bl_idname = "VIEW3D_PT_ubuntunux_v2"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Ubuntunux v2"

    def draw(self, context):
        layout = self.layout
        try:
            if bpy.data.filepath:
                ctx = LayerExportContext.from_path(bpy.data.filepath)
                layout.label(text=f"Layer: {ctx.layer.layer_id} ({ctx.layer.kind})")
            else:
                layout.label(text="Layer: (unsaved .blend)")
        except Exception as exc:  # noqa: BLE001
            layout.label(text=f"Layer error: {exc}")
        layout.operator("re3d.show_asset_layer")
        layout.operator("re3d.inspect_blend_health")
        layout.operator("re3d.validate_humanoid_rig")
        layout.operator("re3d.export_domain")
        layout.operator("re3d.ingest_raw")
        layout.operator("re3d.livelink_push")


_CLASSES = (
    RE3D_OT_show_asset_layer,
    RE3D_OT_inspect_blend_health,
    RE3D_OT_validate_humanoid_rig,
    RE3D_OT_export_domain,
    RE3D_OT_ingest_raw,
    RE3D_OT_livelink_push,
    VIEW3D_PT_ubuntunux_v2,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
