"""Stdlib unit tests for `blender_addon_v2.asset_layer` (`ADR-012`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from blender_addon_v2.asset_layer import (
    ASSET_LAYER_FILE_NAME,
    AssetLayerError,
    LayerExportContext,
    find_layer_root,
    load_layer,
    load_layer_stack,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class AssetLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ubuntunux_py_layer_"))
        self.engine = self.tmp / "engine"
        self.game = self.tmp / "game"
        _write_json(
            self.engine / ASSET_LAYER_FILE_NAME,
            {
                "schema_version": 1,
                "layer_id": "test_engine",
                "kind": "engine",
                "mounts": [
                    {"prefix": "assets", "dir": "assets"},
                    {"prefix": "shaders", "dir": "shaders"},
                ],
                "source_dir": "assets_src",
                "parents": [],
                "allowed_overrides": [],
            },
        )
        _write_json(
            self.game / ASSET_LAYER_FILE_NAME,
            {
                "schema_version": 1,
                "layer_id": "test_game",
                "kind": "game",
                "mounts": [
                    {"prefix": "assets", "dir": "assets"},
                    {"prefix": "game_data", "dir": "game_data"},
                ],
                "source_dir": "assets_src",
                "parents": ["../engine"],
                "allowed_overrides": ["assets/shared.txt"],
            },
        )
        (self.engine / "assets/engine_only.txt").parent.mkdir(parents=True, exist_ok=True)
        (self.engine / "assets/engine_only.txt").write_text("engine", encoding="utf-8")
        (self.engine / "assets/shared.txt").write_text("engine_shared", encoding="utf-8")
        (self.engine / "shaders/base.slang").parent.mkdir(parents=True, exist_ok=True)
        (self.engine / "shaders/base.slang").write_text("// slang", encoding="utf-8")
        (self.game / "assets/shared.txt").parent.mkdir(parents=True, exist_ok=True)
        (self.game / "assets/shared.txt").write_text("game_shared", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_discovery_stack_order_and_resolve(self) -> None:
        nested = self.game / "assets_src/blender/hero.blend"
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_text("", encoding="utf-8")

        self.assertEqual(find_layer_root(nested), self.game.resolve())
        ctx = LayerExportContext.from_path(nested)
        self.assertEqual([l.layer_id for l in ctx.stack], ["test_game", "test_engine"])
        self.assertEqual(ctx.require("assets/shared.txt"), "test_game")
        self.assertEqual(ctx.require("assets/engine_only.txt"), "test_engine")
        self.assertEqual(ctx.require("shaders/base.slang"), "test_engine")
        self.assertIsNone(ctx.resolve("assets/does_not_exist.gltf"))
        with self.assertRaises(AssetLayerError):
            ctx.require("assets/does_not_exist.gltf")

    def test_export_path_confinement(self) -> None:
        ctx = LayerExportContext.from_path(self.game)
        out = Path(ctx.export_path("assets/meshes/hero.gltf"))
        self.assertEqual(out, (self.game / "assets/meshes/hero.gltf").resolve())
        self.assertTrue(out.parent.is_dir())
        self.assertEqual(ctx.logical_path(out), ("test_game", "assets/meshes/hero.gltf"))

        for bad in (
            "",
            "assets_only",
            "../escape.gltf",
            "assets/../../escape.gltf",
            "/tmp/abs.gltf",
            "C:/win/mesh.gltf",
            "shaders/override_denied.slang",
        ):
            with self.assertRaises(AssetLayerError, msg=f"should reject {bad!r}"):
                ctx.export_path(bad)

    def test_validation_rejects_bad_manifests(self) -> None:
        bad_dir = self.tmp / "bad"
        cases = [
            {"schema_version": 2, "layer_id": "a", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}]},
            {"schema_version": 1, "layer_id": "BadID", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}]},
            {"schema_version": 1, "layer_id": "a", "kind": "invalid", "mounts": [{"prefix": "assets", "dir": "assets"}]},
            {"schema_version": 1, "layer_id": "a", "kind": "game", "mounts": []},
            {"schema_version": 1, "layer_id": "a", "kind": "game", "mounts": [{"prefix": "a/b", "dir": "assets"}]},
            {"schema_version": 1, "layer_id": "a", "kind": "game", "mounts": [{"prefix": "assets", "dir": "../x"}]},
            {"schema_version": 1, "layer_id": "a", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}], "allowed_overrides": ["shaders/x"]},
        ]
        for idx, payload in enumerate(cases):
            d = bad_dir / f"case_{idx}"
            _write_json(d / ASSET_LAYER_FILE_NAME, payload)
            with self.assertRaises(AssetLayerError, msg=f"case {idx} should fail"):
                load_layer(d)

        # Cycle
        cyc_a = self.tmp / "cyc_a"
        cyc_b = self.tmp / "cyc_b"
        _write_json(cyc_a / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "ca", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}], "parents": ["../cyc_b"]})
        _write_json(cyc_b / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "cb", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}], "parents": ["../cyc_a"]})
        with self.assertRaises(AssetLayerError):
            load_layer_stack(cyc_a)

        # Duplicate id
        dup_a = self.tmp / "dup_a"
        dup_b = self.tmp / "dup_b"
        _write_json(dup_a / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "dup", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}], "parents": ["../dup_b"]})
        _write_json(dup_b / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "dup", "kind": "engine", "mounts": [{"prefix": "assets", "dir": "assets"}]})
        with self.assertRaises(AssetLayerError):
            load_layer_stack(dup_a)

        # Engine -> Game forbidden
        eng_child = self.tmp / "eng_child"
        game_parent = self.tmp / "game_parent"
        _write_json(eng_child / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "ec", "kind": "engine", "mounts": [{"prefix": "assets", "dir": "assets"}], "parents": ["../game_parent"]})
        _write_json(game_parent / ASSET_LAYER_FILE_NAME, {"schema_version": 1, "layer_id": "gp", "kind": "game", "mounts": [{"prefix": "assets", "dir": "assets"}]})
        with self.assertRaises(AssetLayerError):
            load_layer_stack(eng_child)

    def test_real_engine_repo_and_optional_host_game_stack(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / ASSET_LAYER_FILE_NAME).is_file():
            layer_root = repo_root
        elif (repo_root.parent / ASSET_LAYER_FILE_NAME).is_file():
            layer_root = repo_root.parent
        else:
            self.skipTest("standalone ubuntunux_asset_manager has no enclosing engine asset_layer.json")
        ctx = LayerExportContext.from_path(layer_root)
        self.assertGreaterEqual(len(ctx.stack), 1)
        self.assertEqual(ctx.layer.root, layer_root.resolve())


if __name__ == "__main__":
    unittest.main()
