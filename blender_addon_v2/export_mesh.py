"""Mesh health diagnostics, 65-bone humanoid rig validator, and `GLTF_SEPARATE` exporter."""

from pathlib import Path
from typing import Any, Dict, List


MAX_SKIN_BONES = 65


def _safe_import_bpy():
    import bpy  # type: ignore

    return bpy


def inspect_blend_health(obj: Any) -> Dict[str, Any]:
    """Inspects a Blender mesh or armature object for engine export readiness."""
    errors: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {"name": getattr(obj, "name", "unknown"), "type": getattr(obj, "type", "")}

    if obj is None:
        return {"ok": False, "errors": ["Object is None"], "warnings": [], "metrics": metrics}

    sx, sy, sz = (float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2]))
    metrics["scale"] = [sx, sy, sz]
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        errors.append(f"Non-positive scale detected: {[sx, sy, sz]}")
    elif abs(sx - sy) > 1e-3 or abs(sy - sz) > 1e-3:
        warnings.append(f"Non-uniform scale detected: {[sx, sy, sz]}; apply scale before export")

    if obj.type == "MESH":
        mesh = obj.data
        tri_count = sum(max(len(p.vertices) - 2, 0) for p in mesh.polygons)
        uv_count = len(mesh.uv_layers)
        metrics["vertex_count"] = len(mesh.vertices)
        metrics["triangle_count"] = tri_count
        metrics["uv_layer_count"] = uv_count
        if tri_count == 0:
            errors.append("Mesh has zero triangles")
        if uv_count == 0:
            warnings.append("Mesh has no UV map layer")
    elif obj.type == "ARMATURE":
        bone_count = len(obj.data.bones)
        metrics["bone_count"] = bone_count
        if bone_count > MAX_SKIN_BONES:
            errors.append(f"Bone count {bone_count} exceeds engine limit {MAX_SKIN_BONES}")

    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "metrics": metrics}


def validate_humanoid_rig(armature_obj: Any) -> Dict[str, Any]:
    """Validates a humanoid rig against the 65-bone limit, root bone, and weapon socket empties."""
    errors: List[str] = []
    warnings: List[str] = []
    if armature_obj is None or armature_obj.type != "ARMATURE":
        return {
            "ok": False,
            "errors": ["Expected an ARMATURE object"],
            "warnings": [],
            "bone_count": 0,
            "sockets": [],
        }

    bones = armature_obj.data.bones
    bone_count = len(bones)
    if bone_count > MAX_SKIN_BONES:
        errors.append(f"Armature has {bone_count} bones (max {MAX_SKIN_BONES})")

    roots = [b.name for b in bones if b.parent is None]
    if not roots:
        errors.append("Armature has no root bone")

    if any(float(s) <= 0.0 for s in armature_obj.scale):
        errors.append(f"Armature has non-positive scale: {list(armature_obj.scale)}")

    sockets = [
        c.name
        for c in getattr(armature_obj, "children", [])
        if c.type == "EMPTY" and ("socket" in c.name.lower() or "weapon" in c.name.lower())
    ]
    if not sockets:
        warnings.append("No weapon/socket Empty child found (e.g. hand_r_weapon)")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "bone_count": bone_count,
        "root_bones": roots,
        "sockets": sockets,
    }


def _filter_gltf_kwargs(desired: Dict[str, Any]) -> Dict[str, Any]:
    bpy = _safe_import_bpy()
    rna_keys = set(bpy.ops.export_scene.gltf.get_rna_type().properties.keys())
    return {k: v for k, v in desired.items() if k in rna_keys}


def export_mesh_gltf(
    obj: Any,
    out_gltf_path: str,
    *,
    armature_obj: Any = None,
    include_animations: bool = False,
    export_tangents: bool = True,
) -> Dict[str, Any]:
    """Exports the selected object (and optional armature) as `GLTF_SEPARATE` (`.gltf` + `.bin`)."""
    bpy = _safe_import_bpy()
    out_path = Path(out_gltf_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem_path = str(out_path.with_suffix(""))

    bpy.ops.object.select_all(action="DESELECT")
    if armature_obj is not None:
        armature_obj.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = armature_obj if armature_obj is not None else obj

    has_uvs = obj.type == "MESH" and len(getattr(obj.data, "uv_layers", ())) > 0
    want_tangents = bool(export_tangents and has_uvs)
    desired: Dict[str, Any] = {
        "filepath": stem_path,
        "export_format": "GLTF_SEPARATE",
        "use_selection": True,
        "export_yup": True,
        "export_apply": armature_obj is None,
        "export_texcoords": True,
        "export_normals": True,
        "export_tangents": want_tangents,
        "export_materials": "EXPORT",
        "export_skins": True,
        "export_animations": bool(include_animations),
    }
    if include_animations:
        desired.update(
            {
                "export_animation_mode": "ACTIVE_ACTIONS",
                "export_bake_animation": True,
                "export_optimize_animation_size": False,
                "export_anim_single_armature": True,
            }
        )
    bpy.ops.export_scene.gltf(**_filter_gltf_kwargs(desired))

    gltf_file = out_path.with_suffix(".gltf")
    bin_file = out_path.with_suffix(".bin")
    health = inspect_blend_health(obj)
    return {
        "gltf_path": str(gltf_file),
        "bin_path": str(bin_file),
        "gltf_exists": gltf_file.is_file(),
        "bin_exists": bin_file.is_file(),
        "gltf_bytes": gltf_file.stat().st_size if gltf_file.is_file() else 0,
        "bin_bytes": bin_file.stat().st_size if bin_file.is_file() else 0,
        "export_tangents": want_tangents,
        "health": health,
    }
