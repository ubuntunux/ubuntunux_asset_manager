"""Domain 3 exporter: `.fx` JSON descriptor for Stylized FX & Geometry Nodes preview."""

import json
from pathlib import Path
from typing import Any, Dict


def export_fx_json(fx_id: str, emitter_spec: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    """Writes a schema v2 `.fx` JSON descriptor linking visual curves and `.bank` audio."""
    payload = {
        "schema_version": 2,
        "fx_id": fx_id,
        "emitter": emitter_spec,
    }
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"fx_path": str(p), "bytes": p.stat().st_size, "payload": payload}


def extract_fx_from_blender(obj: Any) -> Dict[str, Any]:
    """Extracts emitter custom properties and Geometry Nodes inputs from a Blender FX object."""
    props: Dict[str, Any] = {}
    if hasattr(obj, "keys"):
        for key in obj.keys():
            if str(key).startswith("_"):
                continue
            val = obj[key]
            if isinstance(val, (int, float, bool, str)):
                props[str(key)] = val
    gn_inputs: Dict[str, Any] = {}
    for mod in getattr(obj, "modifiers", []):
        if getattr(mod, "type", "") == "NODES" and getattr(mod, "node_group", None) is not None:
            gn_inputs["node_group"] = str(mod.node_group.name)
    return {"fx_id": str(getattr(obj, "name", "fx")), "properties": props, "geometry_nodes": gn_inputs}
