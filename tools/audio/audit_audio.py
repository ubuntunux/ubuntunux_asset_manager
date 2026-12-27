#!/usr/bin/env python3
"""Layer-aware procedural audio auditor for ubuntunux-engine & host games (`ADR-013`).

Verifies every `.bank` under the owning layer (or all layers with `--all-layers`):
  1. Valid JSON with resolvable `cooked_ogg_path` (direct path or sibling filename).
  2. Matching source `<source_dir>/audio/<bank_id>.bank.json` layer sources exist.
  3. Acoustic validation (`validate_audio_file`) and critique (`critique_audio`) pass.
  4. Reports orphan `.ogg` files not referenced by any `.bank` as warnings.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any

_AUDIO_DIR = Path(__file__).resolve().parent
_ENGINE_ROOT = _AUDIO_DIR.parents[1]
for p in (str(_AUDIO_DIR), str(_ENGINE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_addon_v2.asset_layer import load_layer_stack  # noqa: E402
from dsp_core import validate_audio_file  # noqa: E402
from sc_pipeline import CATEGORY_PROFILES, critique_audio  # noqa: E402


def audit_project(project_root: Path, all_layers: bool = False) -> dict[str, Any]:
    stack = load_layer_stack(project_root)
    target_layers = stack if all_layers else [stack[0]]

    bank_results: list[dict[str, Any]] = []
    warnings: list[str] = []
    failed_count = 0

    for layer in target_layers:
        if "assets" not in layer.mounts:
            continue
        assets_dir = layer.mount_dir("assets")
        if not assets_dir.is_dir():
            continue

        referenced_oggs: set[Path] = set()
        for bank_path in sorted(assets_dir.rglob("*.bank")):
            errors: list[str] = []
            bank_warnings: list[str] = []
            try:
                bank_data = json.loads(bank_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                bank_results.append({"bank": str(bank_path), "layer_id": layer.layer_id, "ok": False, "errors": [f"bad json: {exc}"]})
                failed_count += 1
                continue

            bank_id = bank_data.get("bank_id", bank_path.stem)
            ogg_field = bank_data.get("cooked_ogg_path")
            ogg_path: Path | None = None
            if isinstance(ogg_field, str) and ogg_field:
                cand_direct = layer.root / ogg_field
                cand_sibling = bank_path.parent / Path(ogg_field).name
                if cand_direct.is_file():
                    ogg_path = cand_direct.resolve()
                elif cand_sibling.is_file():
                    ogg_path = cand_sibling.resolve()
            if ogg_path is None:
                errors.append(f"missing cooked_ogg_path target: {ogg_field!r}")
            else:
                referenced_oggs.add(ogg_path)

            category = "sfx"
            looping = False
            allow_tonal = None
            target_lufs = None
            if layer.source_dir:
                spec_path = layer.root / layer.source_dir / "audio" / f"{bank_id}.bank.json"
                if spec_path.is_file():
                    try:
                        spec = json.loads(spec_path.read_text(encoding="utf-8"))
                        category = spec.get("category") or "sfx"
                        looping = bool(spec.get("looping", False))
                        allow_tonal = spec.get("allow_tonal")
                        target_lufs = spec.get("target_lufs")
                        for idx, lyr in enumerate(spec.get("layers", [])):
                            src_rel = lyr.get("source_path", "")
                            src_file = spec_path.parent / src_rel
                            if not src_file.is_file():
                                errors.append(f"layer[{idx}] source missing: {src_file}")
                    except (OSError, json.JSONDecodeError) as exc:
                        errors.append(f"invalid source spec {spec_path}: {exc}")
                else:
                    bank_warnings.append(f"missing source spec {spec_path.name}; defaulted to sfx/one-shot")
            else:
                bank_warnings.append("layer has no source_dir; defaulted to sfx/one-shot")

            if category not in CATEGORY_PROFILES:
                errors.append(f"unknown category '{category}'")
                category = "sfx"

            val_dict: dict[str, Any] | None = None
            crit_dict: dict[str, Any] | None = None
            if ogg_path is not None:
                stats = validate_audio_file(str(ogg_path), is_loop=looping)
                crit = critique_audio(
                    str(ogg_path),
                    category=category,
                    is_loop=looping,
                    target_lufs=target_lufs,
                    allow_tonal=allow_tonal,
                )
                val_dict = dataclasses.asdict(stats)
                crit_dict = crit.to_dict()
                if not stats.ok:
                    errors.append(f"validate failed: {stats.issues}")
                if not crit.ok:
                    errors.append(f"critique failed: {crit.issues}")

            ok = len(errors) == 0
            if not ok:
                failed_count += 1
            warnings.extend(f"{bank_id}: {w}" for w in bank_warnings)
            bank_results.append(
                {
                    "bank_id": bank_id,
                    "layer_id": layer.layer_id,
                    "bank_path": str(bank_path),
                    "ogg_path": str(ogg_path) if ogg_path else None,
                    "category": category,
                    "looping": looping,
                    "ok": ok,
                    "errors": errors,
                    "warnings": bank_warnings,
                    "validate": val_dict,
                    "critique": crit_dict,
                }
            )

        for ogg_file in sorted(assets_dir.rglob("*.ogg")):
            if ogg_file.resolve() not in referenced_oggs:
                warnings.append(f"orphan ogg (not referenced by any .bank): {ogg_file}")

    return {
        "project_root": str(project_root.resolve()),
        "layers_audited": [l.layer_id for l in target_layers],
        "bank_count": len(bank_results),
        "failed_count": failed_count,
        "warnings": warnings,
        "ok": failed_count == 0,
        "banks": bank_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit cooked .bank and .ogg audio assets across layer(s).")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--all-layers", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = audit_project(Path(args.project_root), all_layers=args.all_layers)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(
            f"[audio-audit:{status}] layers={report['layers_audited']} "
            f"banks={report['bank_count']} failed={report['failed_count']} warnings={len(report['warnings'])}"
        )
        for b in report["banks"]:
            b_stat = "PASS" if b["ok"] else "FAIL"
            crit = b.get("critique") or {}
            print(
                f"  [{b_stat}] {b.get('bank_id', '?')} ({b['layer_id']}, cat={b.get('category', '?')}): "
                f"lufs={crit.get('lufs', 0):.2f} peak_db={crit.get('peak_db', 0):.2f} errors={b['errors']}"
            )
        for w in report["warnings"]:
            print(f"  [WARN] {w}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
