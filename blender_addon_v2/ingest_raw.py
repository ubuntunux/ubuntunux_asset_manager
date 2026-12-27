"""`mesh.ingest_raw`: normalize external/AI meshes into engine-ready `GLTF_SEPARATE`."""

from pathlib import Path
from typing import Any, Dict, Optional

from .export_mesh import export_mesh_gltf


def _clamp_pbr_materials(bpy) -> int:
    clamped = 0
    lo, hi = 30.0 / 255.0, 243.0 / 255.0
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bc = node.inputs.get("Base Color")
                if bc is not None and not bc.is_linked:
                    r, g, b, a = bc.default_value
                    nr, ng, nb = (
                        min(max(float(r), lo), hi),
                        min(max(float(g), lo), hi),
                        min(max(float(b), lo), hi),
                    )
                    if (nr, ng, nb) != (float(r), float(g), float(b)):
                        bc.default_value = (nr, ng, nb, float(a))
                        clamped += 1
                rg = node.inputs.get("Roughness")
                if rg is not None and not rg.is_linked:
                    val = float(rg.default_value)
                    nval = min(max(val, 0.08), 0.95)
                    if nval != val:
                        rg.default_value = nval
                        clamped += 1
    return clamped


def _world_bounds(obj):
    from mathutils import Vector  # type: ignore

    pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))


def ingest_raw_mesh(
    input_path: str,
    out_gltf_path: str,
    target_height_m: float = 1.75,
    max_triangles: int = 12000,
    save_blend_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Imports a raw mesh, normalizes pivot to bottom-center `(0,0,0)` and height to meters,
    decimates if over budget, clamps Principled BSDF PBR ranges, and exports `GLTF_SEPARATE`."""
    import bpy  # type: ignore

    inp = Path(input_path).resolve()
    if not inp.is_file():
        raise FileNotFoundError(f"Input mesh not found: {inp}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = inp.suffix.lower()
    if ext in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=str(inp))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(inp))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(inp))
    else:
        raise ValueError(f"Unsupported mesh extension: {ext}")

    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No MESH objects found after importing raw asset")

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = Path(out_gltf_path).stem

    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()

    # Shift vertices so bottom-center sits cleanly at Blender (0, 0, 0) (Z-up).
    (x0, x1), (y0, y1), (z0, z1) = _world_bounds(obj)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    height_raw = max(z1 - z0, 1e-4)
    scale_factor = float(target_height_m) / height_raw
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * scale_factor
        v.co.y = (v.co.y - cy) * scale_factor
        v.co.z = (v.co.z - z0) * scale_factor
    obj.data.update()

    tris_before = sum(max(len(p.vertices) - 2, 0) for p in obj.data.polygons)
    if tris_before > max_triangles and max_triangles > 0:
        mod = obj.modifiers.new(name="IngestDecimate", type="DECIMATE")
        mod.ratio = max(float(max_triangles) / float(tris_before), 0.05)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    tris_after = sum(max(len(p.vertices) - 2, 0) for p in obj.data.polygons)

    if len(obj.data.uv_layers) == 0:
        obj.data.uv_layers.new(name="UVMap")

    pbr_clamped = _clamp_pbr_materials(bpy)
    bpy.context.view_layer.update()
    _, _, (nz0, nz1) = _world_bounds(obj)
    export_info = export_mesh_gltf(obj, out_gltf_path)
    blend_saved = None
    if save_blend_path:
        bp = Path(save_blend_path).resolve()
        bp.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(bp))
        blend_saved = str(bp)

    return {
        "input_path": str(inp),
        "normalized_height_m": round(nz1 - nz0, 4),
        "pivot_bottom_y": round(nz0, 5),
        "triangles_before": tris_before,
        "triangles_after": tris_after,
        "pbr_clamped": pbr_clamped,
        "blend_path": blend_saved,
        "export": export_info,
    }
