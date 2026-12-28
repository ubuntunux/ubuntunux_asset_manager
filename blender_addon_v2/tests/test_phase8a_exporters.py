"""Stdlib unit tests for Phase 8-A `blender_addon_v2` real exporters."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import types
import unittest

from blender_addon_v2.export_anim import build_anim_sidecar_payload, extract_timeline_markers
from blender_addon_v2.export_fx import extract_fx_from_blender
from blender_addon_v2.export_model import (
    blender_to_engine_vec3,
    extract_colliders_from_hierarchy,
    extract_sockets_from_hierarchy,
    parse_collider_name,
)
from blender_addon_v2.export_scenario import extract_scenario_from_blender
from blender_addon_v2.export_scene import extract_scene_from_blender


class Phase8aExporterTests(unittest.TestCase):
    def test_timeline_marker_pairing_and_sidecar_payload(self) -> None:
        raw = [
            ("swing_whoosh", 6),
            ("hit_start", 12),
            ("hit_end", 24),
            ("orphan_start", 30),
        ]
        markers = extract_timeline_markers(raw, fps=60.0, start_frame=0.0)
        by_name = {m["name"]: m for m in markers}
        self.assertEqual(by_name["swing_whoosh"]["duration_sec"], 0.0)
        self.assertAlmostEqual(by_name["swing_whoosh"]["time_sec"], 0.1, places=4)
        self.assertAlmostEqual(by_name["hit"]["time_sec"], 0.2, places=4)
        self.assertAlmostEqual(by_name["hit"]["duration_sec"], 0.2, places=4)
        self.assertEqual(by_name["orphan"]["duration_sec"], 0.0)

        payload = build_anim_sidecar_payload(
            clip_id="attack_heavy",
            source_rig="hero_rig",
            gltf_rel_or_name="assets/animations/attack_heavy.gltf",
            duration_sec=1.0,
            fps=60.0,
            looping=False,
            root_bone="root",
            markers=markers,
        )
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["clip_id"], "attack_heavy")
        self.assertEqual(len(payload["markers"]), 3)

    def test_collider_parsing_and_socket_extraction(self) -> None:
        self.assertEqual(
            parse_collider_name("UBX_body"),
            {"name": "UBX_body", "shape": "box", "layer": "physics"},
        )
        self.assertEqual(
            parse_collider_name("UCP_torso_camera_collision"),
            {"name": "UCP_torso_camera_collision", "shape": "capsule", "layer": "camera"},
        )
        self.assertEqual(
            parse_collider_name("USP_head"),
            {"name": "USP_head", "shape": "sphere", "layer": "physics"},
        )
        self.assertEqual(
            parse_collider_name("UCX_shield"),
            {"name": "UCX_shield", "shape": "convex", "layer": "physics"},
        )
        self.assertIsNone(parse_collider_name("hero_mesh"))
        self.assertEqual(blender_to_engine_vec3((1.0, 2.0, 3.0)), [1.0, 3.0, 2.0])

        fake_arm = types.SimpleNamespace(
            children=[
                types.SimpleNamespace(
                    name="UBX_body",
                    type="MESH",
                    location=(0.0, 0.0, 0.9),
                    dimensions=(0.6, 0.4, 1.8),
                ),
                types.SimpleNamespace(
                    name="UCP_torso_camera_collision",
                    type="MESH",
                    location=(0.0, 0.0, 1.0),
                    dimensions=(0.5, 0.5, 1.6),
                ),
                types.SimpleNamespace(
                    name="hand_r_weapon",
                    type="EMPTY",
                    parent_type="BONE",
                    parent_bone="hand_r",
                    location=(0.1, 0.2, 0.3),
                ),
            ]
        )
        colliders = extract_colliders_from_hierarchy(fake_arm)
        self.assertEqual(len(colliders), 2)
        self.assertEqual(colliders[1]["layer"], "camera")
        self.assertAlmostEqual(colliders[1]["height"], 1.6, places=4)
        sockets = extract_sockets_from_hierarchy(fake_arm)
        self.assertEqual(sockets, [{"name": "hand_r_weapon", "bone": "hand_r", "offset": [0.1, 0.3, 0.2]}])

    def test_scene_fx_and_scenario_extractors(self) -> None:
        sun = types.SimpleNamespace(
            name="sun_key",
            type="LIGHT",
            location=(1.0, 2.0, 5.0),
            data=types.SimpleNamespace(type="SUN", color=(1.0, 0.9, 0.8), energy=2.5),
        )
        spawn = types.SimpleNamespace(name="SPAWN_player", type="EMPTY", location=(0.0, -3.0, 0.0))
        data = extract_scene_from_blender([sun, spawn])
        self.assertEqual(data["lights"][0]["kind"], "directional")
        self.assertEqual(data["spawns"][0]["position"], [0.0, 0.0, -3.0])

        class FakeFxObj(dict):
            name = "slash_fx"
            modifiers = []

        fx = FakeFxObj(intensity=2.0, _private="ignore")
        fx_info = extract_fx_from_blender(fx)
        self.assertEqual(fx_info["properties"], {"intensity": 2.0})

        scn = types.SimpleNamespace(
            name="intro",
            render=types.SimpleNamespace(fps=30.0),
            frame_start=0,
            frame_end=60,
            timeline_markers=[types.SimpleNamespace(name="cam_cut", frame=30)],
        )
        scn_info = extract_scenario_from_blender(scn)
        self.assertAlmostEqual(scn_info["duration_sec"], 2.0, places=4)
        self.assertAlmostEqual(scn_info["cues"][0]["time_sec"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
