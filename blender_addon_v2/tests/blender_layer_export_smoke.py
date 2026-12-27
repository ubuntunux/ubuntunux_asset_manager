"""Blender background smoke test verifying layer-pinned `re3d.export_domain` (`ADR-012`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

ENGINE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ENGINE_ROOT))

import bpy  # type: ignore
import blender_addon_v2


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ubuntunux_blender_layer_smoke_"))
    try:
        manifest = {
            "schema_version": 1,
            "layer_id": "smoke_game",
            "kind": "game",
            "mounts": [{"prefix": "assets", "dir": "assets"}],
            "source_dir": "assets_src",
            "parents": [],
            "allowed_overrides": [],
        }
        (tmp / "asset_layer.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        blender_addon_v2.register()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
        obj = bpy.context.active_object
        obj.name = "smoke_cube"

        # 1. Unsaved .blend must be rejected.
        unsaved_blocked = False
        try:
            res = bpy.ops.re3d.export_domain(logical_path="assets/meshes/smoke_cube.gltf")
            unsaved_blocked = "CANCELLED" in res
        except RuntimeError:
            unsaved_blocked = True
        assert unsaved_blocked, "unsaved .blend export should be blocked"

        # 2. Save inside the game layer and export valid logical path.
        blend_path = tmp / "assets_src/blender/smoke.blend"
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

        res_ok = bpy.ops.re3d.export_domain(logical_path="assets/meshes/smoke_cube.gltf")
        assert "FINISHED" in res_ok, f"expected FINISHED, got {res_ok}"
        gltf = tmp / "assets/meshes/smoke_cube.gltf"
        bin_file = tmp / "assets/meshes/smoke_cube.bin"
        assert gltf.is_file() and bin_file.is_file(), "exported gltf/bin missing"

        # 3. Traversal and unowned prefix must be blocked and create no files.
        rejected = {}
        for bad in ("../escape.gltf", "shaders/x.gltf"):
            blocked = False
            try:
                res_bad = bpy.ops.re3d.export_domain(logical_path=bad)
                blocked = "CANCELLED" in res_bad
            except RuntimeError:
                blocked = True
            assert blocked, f"expected {bad!r} to be blocked"
            rejected[bad] = True

        assert not (tmp / "escape.gltf").exists(), "traversal file leaked"
        assert not (tmp / "shaders/x.gltf").exists(), "unowned prefix file leaked"

        print(
            "LAYER_EXPORT_SMOKE:"
            + json.dumps(
                {
                    "ok": True,
                    "unsaved_blocked": unsaved_blocked,
                    "gltf_bytes": gltf.stat().st_size,
                    "bin_bytes": bin_file.stat().st_size,
                    "rejected": rejected,
                }
            )
        )
    finally:
        try:
            blender_addon_v2.unregister()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
