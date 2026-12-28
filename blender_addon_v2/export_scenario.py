"""Domain 5 exporter: `.scenario` JSON timeline, `ControlMode` locks & actor/camera tracks."""

import json
from pathlib import Path
from typing import Any, Dict, List


def export_scenario_json(
    scenario_id: str,
    fps: float,
    duration_sec: float,
    control_mode_locks: List[Dict[str, Any]],
    camera_track: List[Dict[str, Any]],
    actor_tracks: List[Dict[str, Any]],
    cues: List[Dict[str, Any]],
    out_path: str,
) -> Dict[str, Any]:
    """Writes a schema v2 `.scenario` JSON file consumed by `sim_kits::scenario_coop`."""
    payload = {
        "schema_version": 2,
        "scenario_id": scenario_id,
        "fps": fps,
        "duration_sec": duration_sec,
        "control_mode_locks": control_mode_locks,
        "camera_track": camera_track,
        "actor_tracks": actor_tracks,
        "cues": cues,
    }
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"scenario_path": str(p), "bytes": p.stat().st_size, "payload": payload}


def extract_scenario_from_blender(scene: Any) -> Dict[str, Any]:
    """Extracts timeline cues and frame range metadata from a Blender scene."""
    render = getattr(scene, "render", None)
    fps = float(getattr(render, "fps", 60.0)) if render is not None else 60.0
    f0 = float(getattr(scene, "frame_start", 0))
    f1 = float(getattr(scene, "frame_end", 60))
    duration_sec = max(0.0, (f1 - f0) / max(fps, 1.0))
    cues = [
        {"name": str(m.name), "time_sec": round(max(0.0, (float(m.frame) - f0) / max(fps, 1.0)), 6)}
        for m in sorted(getattr(scene, "timeline_markers", []), key=lambda x: float(x.frame))
    ]
    return {
        "scenario_id": str(getattr(scene, "name", "scenario")),
        "fps": fps,
        "duration_sec": round(duration_sec, 6),
        "cues": cues,
    }
