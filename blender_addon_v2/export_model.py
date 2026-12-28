"""Domain 2 exporter: `.model` JSON descriptor + hierarchy collider/socket extractors."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_COLLIDER_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("UCX_", "convex"),
    ("UBX_", "box"),
    ("USP_", "sphere"),
    ("UCP_", "capsule"),
)


def blender_to_engine_vec3(co: Any) -> List[float]:
    """Converts Blender RH Z-Up `(x, y, z)` to Engine LH Y-Up `(x, z, y)`."""
    return [round(float(co[0]), 4), round(float(co[2]), 4), round(float(co[1]), 4)]


def parse_collider_name(name: str) -> Optional[Dict[str, str]]:
    """Parses `UCX_*/UBX_*/USP_*/UCP_*` prefixes and `_camera_collision` layer tagging."""
    for prefix, shape in _COLLIDER_PREFIXES:
        if name.startswith(prefix):
            layer = "camera" if name.lower().endswith("_camera_collision") else "physics"
            return {"name": name, "shape": shape, "layer": layer}
    return None


def extract_colliders_from_hierarchy(root_obj: Any) -> List[Dict[str, Any]]:
    """Extracts collider descriptors from child objects matching standard Unreal/engine prefixes."""
    out: List[Dict[str, Any]] = []
    for child in getattr(root_obj, "children", []):
        meta = parse_collider_name(str(getattr(child, "name", "")))
        if meta is None:
            continue
        dims = getattr(child, "dimensions", (1.0, 1.0, 1.0))
        eng_dims = blender_to_engine_vec3(dims)
        loc = getattr(child, "location", (0.0, 0.0, 0.0))
        entry: Dict[str, Any] = {
            "name": meta["name"],
            "shape": meta["shape"],
            "layer": meta["layer"],
            "offset": blender_to_engine_vec3(loc),
            "extents": eng_dims,
        }
        if meta["shape"] in ("sphere", "capsule"):
            entry["radius"] = round(max(eng_dims[0], eng_dims[2]) * 0.5, 4)
            entry["height"] = round(eng_dims[1], 4)
        out.append(entry)
    out.sort(key=lambda c: c["name"])
    return out


def extract_sockets_from_hierarchy(armature_obj: Any) -> List[Dict[str, Any]]:
    """Extracts bone-parented or socket-named Empty children as dynamic attachment sockets."""
    if armature_obj is None:
        return []
    out: List[Dict[str, Any]] = []
    for child in getattr(armature_obj, "children", []):
        if getattr(child, "type", "") != "EMPTY":
            continue
        name = str(getattr(child, "name", ""))
        parent_type = str(getattr(child, "parent_type", ""))
        if parent_type != "BONE" and "socket" not in name.lower() and "weapon" not in name.lower():
            continue
        bone = str(getattr(child, "parent_bone", "")) or name.replace("_socket", "")
        loc = getattr(child, "location", (0.0, 0.0, 0.0))
        out.append(
            {
                "name": name,
                "bone": bone,
                "offset": blender_to_engine_vec3(loc),
            }
        )
    out.sort(key=lambda s: s["name"])
    return out


def export_model_json(
    name: str,
    mesh_rel_path: str,
    materials: List[Dict[str, str]],
    colliders: List[Dict[str, Any]],
    sockets: List[Dict[str, Any]],
    archetype_id: Optional[str],
    out_path: str,
) -> Dict[str, Any]:
    """Writes a schema v2 `.model` JSON file referencing pure-text IDs and `.matinst` paths."""
    payload = {
        "schema_version": 2,
        "name": name,
        "mesh_path": mesh_rel_path.replace("\\", "/"),
        "game_data_archetype_id": archetype_id,
        "material_slots": materials,
        "colliders": colliders,
        "sockets": sockets,
    }
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"model_path": str(p), "bytes": p.stat().st_size, "payload": payload}


def export_model_from_blender(
    root_obj: Any,
    mesh_rel_path: str,
    materials: List[Dict[str, str]],
    archetype_id: Optional[str],
    out_path: str,
    *,
    armature_obj: Any = None,
    layer_ctx: Any = None,
) -> Dict[str, Any]:
    """Extracts colliders & sockets directly from Blender hierarchy and exports `.model` JSON."""
    colliders = extract_colliders_from_hierarchy(root_obj)
    if armature_obj is not None:
        colliders.extend(extract_colliders_from_hierarchy(armature_obj))
        colliders.sort(key=lambda c: c["name"])
    sockets = extract_sockets_from_hierarchy(armature_obj or root_obj)
    target = str(layer_ctx.export_path(out_path)) if layer_ctx is not None else out_path
    return export_model_json(
        name=str(getattr(root_obj, "name", "model")),
        mesh_rel_path=mesh_rel_path,
        materials=materials,
        colliders=colliders,
        sockets=sockets,
        archetype_id=archetype_id,
        out_path=target,
    )
