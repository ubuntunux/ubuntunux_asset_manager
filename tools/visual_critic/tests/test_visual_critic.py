"""Hermetic unit tests for tools/visual_critic (no GPU/torch required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from visual_critic.audit_runner import build_capture_command, build_shots_payload
from visual_critic.contact_sheet import (
    compute_composite_readiness,
    render_contact_sheet,
    write_blind_critic_prompt,
    write_summary_md,
)
from visual_critic.geometry_audit import AssetLayerResolver, audit_scene_geometry, clear_gltf_cache, load_hfield
from visual_critic.visual_2d import audit_visual_2d, crop_cutaway_roi


class VisualCriticUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_gltf_cache()

    def test_asset_layer_resolver_child_overrides_parent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent = base / "engine"
            child = base / "game"
            (parent / "assets" / "scenes").mkdir(parents=True)
            (child / "assets" / "scenes").mkdir(parents=True)
            (parent / "asset_layer.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "layer_id": "engine",
                        "kind": "engine",
                        "mounts": [{"prefix": "assets", "dir": "assets"}],
                        "parents": [],
                    }
                ),
                encoding="utf-8",
            )
            (child / "asset_layer.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "layer_id": "game",
                        "kind": "game",
                        "mounts": [{"prefix": "assets", "dir": "assets"}],
                        "parents": ["../engine"],
                    }
                ),
                encoding="utf-8",
            )
            (parent / "assets" / "scenes" / "shared.scene").write_text("parent", encoding="utf-8")
            (parent / "assets" / "scenes" / "only_parent.scene").write_text("p_only", encoding="utf-8")
            (child / "assets" / "scenes" / "shared.scene").write_text("child", encoding="utf-8")

            resolver = AssetLayerResolver(child)
            shared = resolver.resolve("assets/scenes/shared.scene")
            only_p = resolver.resolve("assets/scenes/only_parent.scene")
            self.assertIsNotNone(shared)
            self.assertEqual(shared.read_text(encoding="utf-8"), "child")
            self.assertIsNotNone(only_p)
            self.assertEqual(only_p.read_text(encoding="utf-8"), "p_only")
            self.assertIsNone(resolver.resolve("assets/scenes/missing.scene"))

    def test_geometry_audit_detects_defects_and_passes_clean_scene(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "assets" / "scenes").mkdir(parents=True)
            (root / "assets" / "meshes").mkdir(parents=True)
            (root / "assets" / "material_instances").mkdir(parents=True)
            (root / "asset_layer.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "layer_id": "test",
                        "kind": "game",
                        "mounts": [{"prefix": "assets", "dir": "assets"}],
                        "parents": [],
                    }
                ),
                encoding="utf-8",
            )
            (root / "assets" / "meshes" / "unit.gltf").write_text(
                json.dumps(
                    {
                        "asset": {"version": "2.0"},
                        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
                        "accessors": [{"count": 8, "min": [-0.5, 0.0, -0.5], "max": [0.5, 2.0, 0.5]}],
                    }
                ),
                encoding="utf-8",
            )
            (root / "assets" / "material_instances" / "unit.matinst").write_text("{}", encoding="utf-8")
            hf_path = root / "assets" / "scenes" / "a.hfield"
            hf_path.write_text(
                json.dumps(
                    {
                        "width": 4,
                        "height": 4,
                        "cell_size_m": 2.0,
                        "origin_xz": [-3.0, -3.0],
                        "heights": [0.0, 0.2, 0.8, 1.5, 0.0, 0.3, 1.0, 2.0, 0.2, 0.6, 1.5, 2.5, 0.5, 1.0, 2.0, 3.0],
                        "hole_mask": [False] * 16,
                    }
                ),
                encoding="utf-8",
            )
            hf = load_hfield(hf_path)
            self.assertIsNotNone(hf)
            self.assertAlmostEqual(hf.sample_height(-3.0, -3.0), 0.0, places=3)

            defaults = {
                "forbid_dummy_placeholder": True,
                "require_hfield": True,
                "require_lights": True,
                "min_actors": 1,
                "max_floating_objects": 0,
                "floating_gap_tolerance_m": 0.25,
                "max_hfield_cell_size_m": 2.5,
                "min_terrain_relief_m": 1.0,
            }

            (root / "assets" / "scenes" / "dummy.scene").write_text(
                json.dumps({"scene_id": "d", "dummy_placeholder": True, "actors": []}), encoding="utf-8"
            )
            res_d = audit_scene_geometry(root, {"id": "d", "scene_path": "assets/scenes/dummy.scene"}, defaults)
            self.assertFalse(res_d["pass"])
            self.assertIn("DUMMY_PLACEHOLDER_SCENE", res_d["defects"])
            self.assertIn("MISSING_HFIELD", res_d["defects"])
            self.assertIn("MISSING_SCENE_LIGHTS", res_d["defects"])

            (root / "assets" / "scenes" / "bad.scene").write_text(
                json.dumps(
                    {
                        "scene_id": "b",
                        "dummy_placeholder": False,
                        "hfield_path": "assets/scenes/a.hfield",
                        "lights": [{"name": "sun"}],
                        "actors": [
                            {
                                "id": "floater",
                                "mesh_path": "assets/meshes/unit.gltf",
                                "material_path": "assets/material_instances/missing.matinst",
                                "transform": [-3.0, 1.5, -3.0],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_b = audit_scene_geometry(root, {"id": "b", "scene_path": "assets/scenes/bad.scene"}, defaults)
            self.assertFalse(res_b["pass"])
            self.assertIn("FLOATING_OBJECTS(1)", res_b["defects"])
            self.assertIn("MISSING_ASSET_REFS(1)", res_b["defects"])

            (root / "assets" / "scenes" / "ok.scene").write_text(
                json.dumps(
                    {
                        "scene_id": "ok",
                        "dummy_placeholder": False,
                        "hfield_path": "assets/scenes/a.hfield",
                        "lights": [{"name": "sun"}],
                        "actors": [
                            {
                                "id": "grounded",
                                "mesh_path": "assets/meshes/unit.gltf",
                                "material_path": "assets/material_instances/unit.matinst",
                                "transform": [-3.0, 0.0, -3.0],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            res_ok = audit_scene_geometry(root, {"id": "ok", "scene_path": "assets/scenes/ok.scene"}, defaults)
            self.assertTrue(res_ok["pass"], res_ok["defects"])

    def test_visual_2d_self_calibration_and_standalone_mode(self) -> None:
        img = Image.new("RGB", (320, 180), (20, 26, 36))
        dr = ImageDraw.Draw(img)
        dr.rectangle([60, 60, 260, 140], fill=(210, 150, 70))
        cropped = crop_cutaway_roi(img)
        self.assertLess(cropped.size[0], 320)

        self_res = audit_visual_2d(img, img, is_cutaway=True)
        self.assertTrue(self_res["has_blueprint"])
        self.assertGreaterEqual(self_res["lab_palette_score"], 99.0)
        self.assertAlmostEqual(self_res["luminance_range_ratio"], 1.0, places=2)

        solo_res = audit_visual_2d(None, img, is_cutaway=False)
        self.assertFalse(solo_res["has_blueprint"])
        self.assertIsNone(solo_res["lab_palette_score"])
        self.assertGreater(solo_res["act_lum_range"], 0.0)

    def test_contact_sheet_and_runner_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            img = Image.new("RGB", (320, 180), (32, 48, 72))
            t1a = {
                "pass": True,
                "defects": [],
                "dummy_placeholder": False,
                "light_count": 1,
                "actor_count": 2,
                "prop_count": 0,
                "missing_asset_refs": [],
                "has_hfield": True,
                "hfield_grid_dims": [17, 17],
                "hfield_cell_size_m": 1.75,
                "hfield_hole_count": 0,
                "terrain_relief_m": 2.1,
                "hfield_y_range": [0.0, 2.7],
                "floating_objects": [],
                "kitbash_modules": 0,
                "unique_kitbash_types": 0,
                "forbidden_asset_hits": [],
                "foliage_clark_evans_r": None,
            }
            t1b = {k: v for k, v in audit_visual_2d(None, img).items() if k not in ("bp_roi", "act_roi")}
            rd = compute_composite_readiness(t1a, t1b, None)
            self.assertGreaterEqual(rd, 0.0)
            self.assertLessEqual(rd, 100.0)

            sheet = out_dir / "contact_sheet_s1.png"
            render_contact_sheet(
                "TestGame",
                {"id": "s1", "label": "Stage 1"},
                None,
                img,
                None,
                [("fp1: Entry", img)],
                t1a,
                t1b,
                None,
                rd,
                None,
                sheet,
            )
            self.assertEqual(Image.open(sheet).size, (2560, 1600))
            write_summary_md(out_dir, "TestGame", {"s1": {"readiness": rd, "tier1a": t1a, "tier1b": t1b, "tier2": None}}, None)
            write_blind_critic_prompt(out_dir, "TestGame", ["s1"])
            self.assertTrue((out_dir / "audit_summary.md").is_file())
            self.assertTrue((out_dir / "blind_critic_prompt.md").is_file())

            stage = {
                "id": "s1",
                "scene_path": "assets/scenes/s1.scene",
                "quarterview_cam": {"pos": [1, 2, 3], "look": [0, 0, 0], "fov": 55},
                "player_eye_cams": [{"id": "fp1", "label": "A", "pos": [0, 1, -5], "look": [0, 1, 0], "fov": 65}],
            }
            shots = build_shots_payload(stage)
            self.assertEqual(len(shots), 2)
            cmd = build_capture_command(Path("/bin/app"), stage, Path("/tmp/a.json"), out_dir, {"extra_args": ["--skip-cutscene"]})
            self.assertIn("--no-hud", cmd)
            self.assertIn("--skip-cutscene", cmd)


if __name__ == "__main__":
    unittest.main()
