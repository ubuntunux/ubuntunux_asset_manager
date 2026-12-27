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
