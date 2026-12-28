"""Domain 4 exporter: `.scene` JSON + simultaneous CPU LOD0 `.hfield` with cave `hole_mask`."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _blender_to_engine_xyz(co) -> List[float]:
    # Blender RH Z-Up (x, y, z) -> Engine LH Y-Up (x, z, y)
    return [float(co[0]), float(co[2]), float(co[1])]


def extract_hfield_from_terrain(
    terrain_obj: Any,
    hole_objs: Optional[List[Any]],
    grid_w: int,
    grid_h: int,
    out_hfield_path: str,
) -> Dict[str, Any]:
    """Samples a Blender terrain mesh onto a regular XZ `.hfield` grid with cave hole cutouts."""
    w = max(int(grid_w), 2)
    h = max(int(grid_h), 2)
    verts_engine = [_blender_to_engine_xyz(terrain_obj.matrix_world @ v.co) for v in terrain_obj.data.vertices]
    if not verts_engine:
        raise ValueError("Terrain mesh has no vertices")

    min_x = min(v[0] for v in verts_engine)
    max_x = max(v[0] for v in verts_engine)
    min_z = min(v[2] for v in verts_engine)
    max_z = max(v[2] for v in verts_engine)
    span_x = max(max_x - min_x, 1.0)
    span_z = max(max_z - min_z, 1.0)
    cell_size_m = max(span_x / (w - 1), span_z / (h - 1))

    hole_boxes = []
    for ho in hole_objs or []:
        pts = [_blender_to_engine_xyz(ho.matrix_world @ v.co) for v in ho.data.vertices]
        if pts:
            hole_boxes.append(
                (
                    min(p[0] for p in pts),
                    max(p[0] for p in pts),
                    min(p[2] for p in pts),
                    max(p[2] for p in pts),
                )
            )

    heights: List[float] = []
    hole_mask: List[bool] = []
    for gz in range(h):
        for gx in range(w):
            wx = min_x + gx * cell_size_m
            wz = min_z + gz * cell_size_m
            # Nearest-vertex deterministic height sample (fast & exact for regular terrain grids).
            nearest = min(verts_engine, key=lambda v: (v[0] - wx) ** 2 + (v[2] - wz) ** 2)
            heights.append(round(nearest[1], 4))
            is_hole = any(bx0 <= wx <= bx1 and bz0 <= wz <= bz1 for bx0, bx1, bz0, bz1 in hole_boxes)
            hole_mask.append(is_hole)

    payload = {
        "width": w,
        "height": h,
        "cell_size_m": round(cell_size_m, 4),
        "origin_xz": [round(min_x, 4), round(min_z, 4)],
        "heights": heights,
        "hole_mask": hole_mask,
    }
    p = Path(out_hfield_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "hfield_path": str(p),
        "width": w,
        "height": h,
        "cell_size_m": payload["cell_size_m"],
        "hole_cells": sum(1 for flag in hole_mask if flag),
    }


def export_game_scene(
    scene_id: str,
    actors: List[Dict[str, Any]],
    lights: List[Dict[str, Any]],
    terrain_obj: Any,
    hole_objs: Optional[List[Any]],
    out_scene_path: str,
    out_hfield_path: str,
    hfield_rel_path: Optional[str] = None,
    grid_w: int = 17,
    grid_h: int = 17,
) -> Dict[str, Any]:
    """Exports `.scene` JSON alongside its CPU LOD0 `.hfield` terrain sidecar."""
    hfield_info = extract_hfield_from_terrain(terrain_obj, hole_objs, grid_w, grid_h, out_hfield_path)
    scene_payload = {
        "schema_version": 2,
        "scene_id": scene_id,
        "dummy_placeholder": False,
        "hfield_path": (hfield_rel_path or Path(out_hfield_path).name).replace("\\", "/"),
        "actors": actors,
        "lights": lights,
    }
    sp = Path(out_scene_path).resolve()
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(scene_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "scene_path": str(sp),
        "scene_bytes": sp.stat().st_size,
        "hfield": hfield_info,
    }


def extract_scene_from_blender(objects: List[Any]) -> Dict[str, Any]:
    """Extracts LH Y-Up actors, lights (`SUN`/`POINT`/`SPOT`), and `SPAWN_*` markers from objects."""
    actors: List[Dict[str, Any]] = []
    lights: List[Dict[str, Any]] = []
    spawns: List[Dict[str, Any]] = []
    for obj in objects:
        otype = str(getattr(obj, "type", ""))
        name = str(getattr(obj, "name", "unnamed"))
        pos = _blender_to_engine_xyz(getattr(obj, "location", (0.0, 0.0, 0.0)))
        if otype == "LIGHT":
            ldata = getattr(obj, "data", None)
            ltype = str(getattr(ldata, "type", "SUN")).lower()
            kind = "directional" if ltype == "sun" else ltype
            color = list(getattr(ldata, "color", (1.0, 1.0, 1.0)))
            lights.append(
                {
                    "name": name,
                    "kind": kind,
                    "color_rgb": [round(float(c), 4) for c in color[:3]],
                    "intensity": round(float(getattr(ldata, "energy", 1.0)), 4),
                    "position": [round(v, 4) for v in pos],
                }
            )
        elif otype == "EMPTY" and name.upper().startswith("SPAWN_"):
            spawns.append({"name": name, "position": [round(v, 4) for v in pos]})
        elif otype == "MESH" and not name.startswith(("UCX_", "UBX_", "USP_", "UCP_", "Terrain")):
            actors.append(
                {
                    "id": name,
                    "mesh_path": str(obj.get("mesh_path", f"assets/meshes/{name}.gltf")),
                    "material_path": str(
                        obj.get("material_path", f"assets/material_instances/{name}.matinst")
                    ),
                    "transform": [round(v, 4) for v in pos],
                }
            )
    return {"actors": actors, "lights": lights, "spawns": spawns}
