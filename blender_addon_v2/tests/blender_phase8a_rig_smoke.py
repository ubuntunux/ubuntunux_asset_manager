"""Headless Blender 5.3.1 smoke script for Phase 8-A real exporters (`LayerExportContext`).

Usage:
  blender --background --python blender_phase8a_rig_smoke.py -- --out-layer /tmp/p8a_layer
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore

ADDON_PARENT = Path(__file__).resolve().parents[2]
if str(ADDON_PARENT) not in sys.path:
    sys.path.insert(0, str(ADDON_PARENT))

from blender_addon_v2.asset_layer import LayerExportContext
from blender_addon_v2.export_anim import assign_action_with_slot, export_all_shared_clips
from blender_addon_v2.export_fx import export_fx_json, extract_fx_from_blender
from blender_addon_v2.export_mesh import export_mesh_gltf, validate_humanoid_rig
from blender_addon_v2.export_model import export_model_from_blender
from blender_addon_v2.export_scenario import export_scenario_json, extract_scenario_from_blender
from blender_addon_v2.export_scene import export_game_scene, extract_scene_from_blender


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--out-layer", required=True)
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _build_armature():
    arm_data = bpy.data.armatures.new("test_fighter_rig_data")
    arm_obj = bpy.data.objects.new("test_fighter_rig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    specs = [
        ("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.25)),
        ("spine", "root", (0.0, 0.0, 0.25), (0.0, 0.0, 0.85)),
        ("chest", "spine", (0.0, 0.0, 0.85), (0.0, 0.0, 1.35)),
        ("upper_arm_r", "chest", (0.2, 0.0, 1.3), (0.55, 0.0, 1.3)),
        ("hand_r", "upper_arm_r", (0.55, 0.0, 1.3), (0.8, 0.0, 1.3)),
    ]
    created = {}
    for name, parent, head, tail in specs:
        eb = arm_data.edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        if parent:
            eb.parent = created[parent]
        created[name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _build_skinned_mesh(arm_obj):
    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0.0, 0.0, 0.9))
    mesh_obj = bpy.context.active_object
    mesh_obj.name = "test_fighter"
    mesh_obj.scale = (0.8, 0.5, 2.2)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Ensure UV layer exists for MikkTSpace tangents.
    if not mesh_obj.data.uv_layers:
        mesh_obj.data.uv_layers.new(name="UVMap")

    # Assign vertex groups matching bones deterministically by height.
    bone_names = ["root", "spine", "chest", "upper_arm_r", "hand_r"]
    groups = {n: mesh_obj.vertex_groups.new(name=n) for n in bone_names}
    for v in mesh_obj.data.vertices:
        z = v.co.z
        x = v.co.x
        if z < 0.45:
            groups["root"].add([v.index], 1.0, "REPLACE")
        elif z < 1.0:
            groups["spine"].add([v.index], 0.7, "REPLACE")
            groups["chest"].add([v.index], 0.3, "REPLACE")
        elif x > 0.15:
            groups["upper_arm_r"].add([v.index], 0.6, "REPLACE")
            groups["hand_r"].add([v.index], 0.4, "REPLACE")
        else:
            groups["chest"].add([v.index], 1.0, "REPLACE")

    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    return mesh_obj


def _attach_colliders_and_socket(arm_obj) -> None:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.9))
    ubx = bpy.context.active_object
    ubx.name = "UBX_body"
    ubx.scale = (0.55, 0.4, 1.7)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ubx.parent = arm_obj

    bpy.ops.mesh.primitive_cylinder_add(radius=0.35, depth=1.6, location=(0.0, 0.0, 0.95))
    ucp = bpy.context.active_object
    ucp.name = "UCP_torso_camera_collision"
    ucp.parent = arm_obj

    sock = bpy.data.objects.new("hand_r_weapon", None)
    sock.empty_display_type = "ARROWS"
    bpy.context.collection.objects.link(sock)
    sock.parent = arm_obj
    sock.parent_type = "BONE"
    sock.parent_bone = "hand_r"
    sock.location = (0.0, 0.1, 0.0)


def _create_action(arm_obj, name: str, end_frame: int, bone_rot_angles: dict, markers=None):
    action = bpy.data.actions.new(name=name)
    assign_action_with_slot(arm_obj, action)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    for frame, angles in bone_rot_angles.items():
        bpy.context.scene.frame_set(frame)
        for bname, euler in angles.items():
            pb = arm_obj.pose.bones[bname]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = euler
            pb.keyframe_insert(data_path="rotation_euler", frame=frame)
            if bname == "root":
                pb.location = (0.0, 0.02 * (frame / max(end_frame, 1)), 0.0)
                pb.keyframe_insert(data_path="location", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    for m_name, m_frame in markers or []:
        pm = action.pose_markers.new(name=m_name)
        pm.frame = m_frame
    return action


def main() -> None:
    args = _parse_args()
    out_layer = Path(args.out_layer).resolve()
    out_layer.mkdir(parents=True, exist_ok=True)
    manifest_path = out_layer / "asset_layer.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "layer_id": "phase8a_smoke",
                "kind": "game",
                "mounts": [{"prefix": "assets", "dir": "assets"}],
                "source_dir": "assets_src",
                "parents": [],
                "allowed_overrides": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ctx = LayerExportContext.from_path(out_layer)

    _clear_scene()
    bpy.context.scene.render.fps = 60
    arm_obj = _build_armature()
    mesh_obj = _build_skinned_mesh(arm_obj)
    _attach_colliders_and_socket(arm_obj)

    rig_report = validate_humanoid_rig(arm_obj)
    assert rig_report["ok"], f"rig validation failed: {rig_report}"

    _create_action(
        arm_obj,
        "idle",
        30,
        {
            0: {"root": (0.0, 0.0, 0.0), "spine": (0.0, 0.0, 0.0)},
            15: {"root": (0.0, 0.0, 0.0), "spine": (0.08, 0.0, 0.0)},
            30: {"root": (0.0, 0.0, 0.0), "spine": (0.0, 0.0, 0.0)},
        },
        markers=[("breathe", 15)],
    )
    _create_action(
        arm_obj,
        "walk",
        30,
        {
            0: {"root": (0.0, 0.0, 0.0), "upper_arm_r": (-0.3, 0.0, 0.0)},
            15: {"root": (0.0, 0.0, 0.0), "upper_arm_r": (0.35, 0.0, 0.0)},
            30: {"root": (0.0, 0.0, 0.0), "upper_arm_r": (-0.3, 0.0, 0.0)},
        },
        markers=[("footstep_r", 15)],
    )
    attack_act = _create_action(
        arm_obj,
        "attack_heavy",
        36,
        {
            0: {"root": (0.0, 0.0, 0.0), "upper_arm_r": (0.0, 0.0, 0.0), "chest": (0.0, 0.0, 0.0)},
            18: {
                "root": (0.0, 0.0, 0.0),
                "upper_arm_r": (-1.2, 0.0, 0.2),
                "chest": (0.25, 0.0, -0.3),
            },
            36: {"root": (0.0, 0.0, 0.0), "upper_arm_r": (0.0, 0.0, 0.0), "chest": (0.0, 0.0, 0.0)},
        },
        markers=[("hit_start", 12), ("hit_end", 24), ("whoosh", 10)],
    )

    # 1. Skinned mesh with MikkTSpace tangents (split animations)
    mesh_res = export_mesh_gltf(
        mesh_obj,
        ctx.export_path("assets/meshes/test_fighter.gltf"),
        armature_obj=arm_obj,
        include_animations=False,
        export_tangents=True,
    )
    assert mesh_res["gltf_exists"] and mesh_res["bin_exists"]

    # 2. Embedded single-file skinned mesh + active animation
    assign_action_with_slot(arm_obj, attack_act)
    bpy.context.scene.frame_start = 0
    bpy.context.scene.frame_end = 36
    emb_res = export_mesh_gltf(
        mesh_obj,
        ctx.export_path("assets/meshes/test_fighter_embedded.gltf"),
        armature_obj=arm_obj,
        include_animations=True,
        export_tangents=True,
    )
    assert emb_res["gltf_exists"] and emb_res["bin_exists"]

    # 3. Split shared animation clips + .anim.json sidecars
    clips_res = export_all_shared_clips(
        arm_obj,
        ["idle", "walk", "attack_heavy"],
        "assets/animations",
        fps=60.0,
        root_bone="root",
        layer_ctx=ctx,
    )

    # 4. .model with extracted colliders + _camera_collision + hand_r_weapon socket
    model_res = export_model_from_blender(
        mesh_obj,
        "assets/meshes/test_fighter.gltf",
        [{"slot": "default", "material_path": "assets/material_instances/test_fighter.matinst"}],
        "test_fighter_archetype",
        "assets/models/test_fighter.model",
        armature_obj=arm_obj,
        layer_ctx=ctx,
    )

    # 5. .scene + .hfield with sun light + SPAWN_player
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=10.0)
    terrain = bpy.context.active_object
    terrain.name = "Terrain_arena"
    sun_data = bpy.data.lights.new("sun_key", type="SUN")
    sun_data.energy = 2.0
    sun_obj = bpy.data.objects.new("sun_key", sun_data)
    sun_obj.rotation_euler = (math.radians(45.0), 0.0, math.radians(-30.0))
    bpy.context.collection.objects.link(sun_obj)
    spawn = bpy.data.objects.new("SPAWN_player", None)
    bpy.context.collection.objects.link(spawn)
    scn_ext = extract_scene_from_blender([sun_obj, spawn])
    scene_res = export_game_scene(
        "test_rig_arena",
        [
            {
                "id": "test_fighter",
                "mesh_path": "assets/meshes/test_fighter.gltf",
                "material_path": "assets/material_instances/test_fighter.matinst",
                "transform": [0.0, 0.0, 0.0],
            }
        ],
        scn_ext["lights"],
        terrain,
        None,
        ctx.export_path("assets/scenes/test_rig_arena.scene"),
        ctx.export_path("assets/scenes/test_rig_arena.hfield"),
        hfield_rel_path="assets/scenes/test_rig_arena.hfield",
        grid_w=9,
        grid_h=9,
    )

    # 6. .fx & .scenario
    fx_obj = bpy.data.objects.new("test_slash", None)
    fx_obj["intensity"] = 1.5
    bpy.context.collection.objects.link(fx_obj)
    fx_ext = extract_fx_from_blender(fx_obj)
    fx_res = export_fx_json("test_slash", fx_ext, ctx.export_path("assets/fx/test_slash.fx"))
    tl_m = bpy.context.scene.timeline_markers.new("intro_start")
    tl_m.frame = 0
    sc_ext = extract_scenario_from_blender(bpy.context.scene)
    scenario_res = export_scenario_json(
        sc_ext["scenario_id"],
        sc_ext["fps"],
        sc_ext["duration_sec"],
        [],
        [],
        [],
        sc_ext["cues"],
        ctx.export_path("assets/scenarios/test_intro.scenario"),
    )

    summary = {
        "rig_bones": rig_report["bone_count"],
        "mesh_tangents": mesh_res["export_tangents"],
        "embedded_bytes": emb_res["gltf_bytes"],
        "clips": [c["clip_id"] for c in clips_res],
        "colliders": len(model_res["payload"]["colliders"]),
        "sockets": len(model_res["payload"]["sockets"]),
        "hfield_width": scene_res["hfield"]["width"],
        "fx_bytes": fx_res["bytes"],
        "scenario_bytes": scenario_res["bytes"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
