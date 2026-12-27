"""Domain 2 exporter: `.model` JSON descriptor (pure text refs, zero `data.blend`)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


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
