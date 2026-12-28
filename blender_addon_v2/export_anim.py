"""Split shared/retargetable glTF animation clip exporter + timeline marker extractor (`Phase 8-A`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .export_mesh import _filter_gltf_kwargs, _safe_import_bpy


def _raw_marker_pairs(source: Any) -> List[Tuple[str, float]]:
    if isinstance(source, (list, tuple)):
        return [(str(name), float(frame)) for name, frame in source]
    pose_markers = getattr(source, "pose_markers", None)
    if pose_markers is not None and len(pose_markers) > 0:
        return [(str(m.name), float(m.frame)) for m in pose_markers]
    tl_markers = getattr(source, "timeline_markers", None)
    if tl_markers is not None and len(tl_markers) > 0:
        return [(str(m.name), float(m.frame)) for m in tl_markers]
    return []


def extract_timeline_markers(
    action_or_scene: Any,
    fps: float = 60.0,
    start_frame: float = 0.0,
) -> List[Dict[str, Any]]:
    """Extracts pose/timeline markers and pairs `<tag>_start` / `<tag>_end` into ranged events."""
    fps_safe = max(float(fps), 1.0)
    raw = sorted(_raw_marker_pairs(action_or_scene), key=lambda pair: (pair[1], pair[0]))
    starts: Dict[str, float] = {}
    markers: List[Dict[str, Any]] = []

    for name, frame in raw:
        if name.endswith("_start"):
            tag = name[: -len("_start")]
            starts[tag] = frame
        elif name.endswith("_end"):
            tag = name[: -len("_end")]
            f_start = starts.pop(tag, frame)
            duration = max(0.0, (frame - f_start) / fps_safe)
            markers.append(
                {
                    "name": tag,
                    "tag": tag,
                    "time_sec": round(max(0.0, (f_start - start_frame) / fps_safe), 6),
                    "duration_sec": round(duration, 6),
                    "frame": round(f_start, 3),
                }
            )
        else:
            markers.append(
                {
                    "name": name,
                    "tag": name,
                    "time_sec": round(max(0.0, (frame - start_frame) / fps_safe), 6),
                    "duration_sec": 0.0,
                    "frame": round(frame, 3),
                }
            )

    for tag, f_start in starts.items():
        markers.append(
            {
                "name": tag,
                "tag": tag,
                "time_sec": round(max(0.0, (f_start - start_frame) / fps_safe), 6),
                "duration_sec": 0.0,
                "frame": round(f_start, 3),
            }
        )
    markers.sort(key=lambda m: (m["time_sec"], m["name"]))
    return markers


def assign_action_with_slot(armature_obj: Any, action: Any) -> None:
    """Assigns a Blender action (including Blender 5.3 slotted actions) cleanly to an object."""
    if armature_obj.animation_data is None:
        armature_obj.animation_data_create()
    armature_obj.animation_data.action = action
    slots = getattr(action, "slots", None)
    if slots and len(slots) > 0 and hasattr(armature_obj.animation_data, "action_slot"):
        chosen = None
        for slot in slots:
            if getattr(slot, "target_id_type", "") == "OBJECT":
                chosen = slot
                break
        armature_obj.animation_data.action_slot = chosen or slots[0]


def build_anim_sidecar_payload(
    clip_id: str,
    source_rig: str,
    gltf_rel_or_name: str,
    duration_sec: float,
    fps: float,
    looping: bool,
    root_bone: str,
    markers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Builds the schema v2 `.anim.json` sidecar dict."""
    return {
        "schema_version": 2,
        "clip_id": clip_id,
        "source_rig": source_rig,
        "gltf_path": gltf_rel_or_name.replace("\\", "/"),
        "root_bone": root_bone,
        "fps": float(fps),
        "duration_sec": round(float(duration_sec), 6),
        "looping": bool(looping),
        "markers": [
            {
                "name": m["name"],
                "tag": m["tag"],
                "time_sec": float(m["time_sec"]),
                "duration_sec": float(m.get("duration_sec", 0.0)),
            }
            for m in markers
        ],
    }


def export_shared_anim_clip(
    armature_obj: Any,
    action_name: str,
    out_gltf_path: str,
    *,
    out_meta_path: Optional[str] = None,
    fps: float = 60.0,
    root_bone: str = "root",
    looping: bool = True,
    layer_ctx: Any = None,
) -> Dict[str, Any]:
    """Exports a single armature Action as a split shared `.gltf` + `.anim.json` sidecar."""
    bpy = _safe_import_bpy()
    action = bpy.data.actions.get(action_name)
    if action is None:
        raise ValueError(f"Blender action not found: {action_name}")

    gltf_resolved = (
        Path(layer_ctx.export_path(out_gltf_path))
        if layer_ctx is not None
        else Path(out_gltf_path).resolve()
    )
    meta_logical = out_meta_path or str(Path(out_gltf_path).with_suffix(".anim.json"))
    meta_resolved = (
        Path(layer_ctx.export_path(meta_logical))
        if layer_ctx is not None
        else Path(meta_logical).resolve()
    )
    gltf_resolved.parent.mkdir(parents=True, exist_ok=True)
    meta_resolved.parent.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    old_start, old_end, old_fps = scene.frame_start, scene.frame_end, scene.render.fps
    old_action = armature_obj.animation_data.action if armature_obj.animation_data else None
    try:
        f0, f1 = float(action.frame_range[0]), float(action.frame_range[1])
        scene.frame_start = int(round(f0))
        scene.frame_end = max(int(round(f1)), int(round(f0)) + 1)
        scene.render.fps = int(round(fps))
        assign_action_with_slot(armature_obj, action)

        bpy.ops.object.select_all(action="DESELECT")
        armature_obj.select_set(True)
        bpy.context.view_layer.objects.active = armature_obj

        desired = {
            "filepath": str(gltf_resolved.with_suffix("")),
            "export_format": "GLTF_SEPARATE",
            "use_selection": True,
            "export_yup": True,
            "export_apply": False,
            "export_skins": True,
            "export_animations": True,
            "export_animation_mode": "ACTIVE_ACTIONS",
            "export_bake_animation": True,
            "export_optimize_animation_size": False,
            "export_anim_single_armature": True,
            "export_anim_slide_to_zero": True,
        }
        bpy.ops.export_scene.gltf(**_filter_gltf_kwargs(desired))

        markers = extract_timeline_markers(action, fps=fps, start_frame=f0)
        duration_sec = max(0.0, (f1 - f0) / max(float(fps), 1.0))
        gltf_ref = out_gltf_path if layer_ctx is not None else gltf_resolved.name
        payload = build_anim_sidecar_payload(
            clip_id=action_name,
            source_rig=armature_obj.name,
            gltf_rel_or_name=gltf_ref,
            duration_sec=duration_sec,
            fps=fps,
            looping=looping,
            root_bone=root_bone,
            markers=markers,
        )
        meta_resolved.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    finally:
        scene.frame_start, scene.frame_end, scene.render.fps = old_start, old_end, old_fps
        if old_action is not None:
            assign_action_with_slot(armature_obj, old_action)

    gltf_file = gltf_resolved.with_suffix(".gltf")
    bin_file = gltf_resolved.with_suffix(".bin")
    return {
        "clip_id": action_name,
        "gltf_path": str(gltf_file),
        "bin_path": str(bin_file),
        "meta_path": str(meta_resolved),
        "gltf_exists": gltf_file.is_file(),
        "bin_exists": bin_file.is_file(),
        "duration_sec": payload["duration_sec"],
        "markers": payload["markers"],
    }


def export_all_shared_clips(
    armature_obj: Any,
    action_names: Sequence[str],
    out_dir: str,
    *,
    fps: float = 60.0,
    root_bone: str = "root",
    layer_ctx: Any = None,
) -> List[Dict[str, Any]]:
    """Batch-exports multiple named Actions into split shared `.gltf` + `.anim.json` files."""
    base = out_dir.rstrip("/\\")
    results = []
    for name in action_names:
        looping = not any(tok in name.lower() for tok in ("attack", "death", "hit", "dodge"))
        results.append(
            export_shared_anim_clip(
                armature_obj,
                name,
                f"{base}/{name}.gltf",
                out_meta_path=f"{base}/{name}.anim.json",
                fps=fps,
                root_bone=root_bone,
                looping=looping,
                layer_ctx=layer_ctx,
            )
        )
    return results
