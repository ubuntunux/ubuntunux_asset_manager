#!/usr/bin/env python3
"""Unified CLI for 3-tier visual cross-verification (ubuntunux_asset_manager)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visual_critic.contact_sheet import (
    compute_composite_readiness,
    render_contact_sheet,
    write_blind_critic_prompt,
    write_summary_md,
)
from visual_critic.geometry_audit import audit_scene_geometry, clear_gltf_cache
from visual_critic.visual_2d import audit_visual_2d


def _resolve_blueprint_path(project_root: Path, stage_cfg: dict[str, Any]) -> Path | None:
    bp_rel = stage_cfg.get("blueprint")
    if bp_rel:
        cand = project_root / str(bp_rel)
        return cand if cand.is_file() else None
    # Auto-discover optional blueprint image placed in docs/visual_blueprints/
    sid = stage_cfg["id"]
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        cand = project_root / "docs" / "visual_blueprints" / f"blueprint_{sid}{ext}"
        if cand.is_file():
            return cand
    return None


def _run_self_test(no_gpu: bool) -> int:
    print("[Self-Test] Running hermetic visual_critic self-test...")
    with tempfile.TemporaryDirectory(prefix="ubx_vc_selftest_") as td:
        root = Path(td)
        scenes = root / "assets" / "scenes"
        meshes = root / "assets" / "meshes"
        mats = root / "assets" / "material_instances"
        out_dir = root / "out"
        scenes.mkdir(parents=True)
        meshes.mkdir(parents=True)
        mats.mkdir(parents=True)
        out_dir.mkdir(parents=True)

        # Minimal valid asset_layer.json
        (root / "asset_layer.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "layer_id": "selftest",
                    "kind": "game",
                    "mounts": [{"prefix": "assets", "dir": "assets"}],
                    "parents": [],
                }
            ),
            encoding="utf-8",
        )
        # Minimal valid glTF cube bounds [0,0,0]..[1,2,1]
        (meshes / "hero.gltf").write_text(
            json.dumps(
                {
                    "asset": {"version": "2.0"},
                    "meshes": [
                        {
                            "primitives": [
                                {"attributes": {"POSITION": 0}},
                            ]
                        }
                    ],
                    "accessors": [
                        {"count": 8, "min": [-0.5, 0.0, -0.5], "max": [0.5, 2.0, 0.5]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (mats / "hero.matinst").write_text("{}", encoding="utf-8")

        # Valid hfield (4x4, cell=2.0m, relief > 1.5m)
        heights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.5, 0.0, 0.5, 1.5, 2.5, 0.5, 1.5, 2.5, 3.0]
        (scenes / "arena.hfield").write_text(
            json.dumps(
                {
                    "width": 4,
                    "height": 4,
                    "cell_size_m": 2.0,
                    "origin_xz": [-3.0, -3.0],
                    "heights": heights,
                    "hole_mask": [False] * 16,
                }
            ),
            encoding="utf-8",
        )
        # Coarse hfield (cell=5.0m)
        (scenes / "coarse.hfield").write_text(
            json.dumps(
                {
                    "width": 4,
                    "height": 4,
                    "cell_size_m": 5.0,
                    "origin_xz": [-7.5, -7.5],
                    "heights": [0.0] * 16,
                    "hole_mask": [False] * 16,
                }
            ),
            encoding="utf-8",
        )

        # Scenes
        (scenes / "dummy.scene").write_text(
            json.dumps({"scene_id": "dummy", "dummy_placeholder": True, "actors": []}), encoding="utf-8"
        )
        (scenes / "floating.scene").write_text(
            json.dumps(
                {
                    "scene_id": "floating",
                    "dummy_placeholder": False,
                    "hfield_path": "assets/scenes/arena.hfield",
                    "lights": [{"name": "sun"}],
                    "actors": [
                        {
                            "id": "hero",
                            "mesh_path": "assets/meshes/hero.gltf",
                            "material_path": "assets/material_instances/hero.matinst",
                            "transform": [-2.0, 2.0, -2.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (scenes / "coarse.scene").write_text(
            json.dumps(
                {
                    "scene_id": "coarse",
                    "dummy_placeholder": False,
                    "hfield_path": "assets/scenes/coarse.hfield",
                    "lights": [{"name": "sun"}],
                    "actors": [
                        {
                            "id": "hero",
                            "mesh_path": "assets/meshes/hero.gltf",
                            "material_path": "assets/material_instances/hero.matinst",
                            "transform": [0.0, 0.0, 0.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (scenes / "clean.scene").write_text(
            json.dumps(
                {
                    "scene_id": "clean",
                    "dummy_placeholder": False,
                    "hfield_path": "assets/scenes/arena.hfield",
                    "lights": [{"name": "sun"}],
                    "actors": [
                        {
                            "id": "hero",
                            "mesh_path": "assets/meshes/hero.gltf",
                            "material_path": "assets/material_instances/hero.matinst",
                            "transform": [-2.0, 0.0, -2.0],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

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
        clear_gltf_cache()
        g_dummy = audit_scene_geometry(root, {"id": "d", "scene_path": "assets/scenes/dummy.scene"}, defaults)
        assert not g_dummy["pass"] and "DUMMY_PLACEHOLDER_SCENE" in g_dummy["defects"], g_dummy
        assert "MISSING_HFIELD" in g_dummy["defects"], g_dummy

        g_float = audit_scene_geometry(root, {"id": "f", "scene_path": "assets/scenes/floating.scene"}, defaults)
        assert not g_float["pass"] and any(d.startswith("FLOATING_OBJECTS") for d in g_float["defects"]), g_float

        g_coarse = audit_scene_geometry(root, {"id": "c", "scene_path": "assets/scenes/coarse.scene"}, defaults)
        assert not g_coarse["pass"] and any(d.startswith("COARSE_HFIELD_GRID") for d in g_coarse["defects"]), g_coarse

        g_clean = audit_scene_geometry(root, {"id": "ok", "scene_path": "assets/scenes/clean.scene"}, defaults)
        assert g_clean["pass"], f"Expected clean scene PASS, got {g_clean['defects']}"
        print("  Tier 1A checks: PASS (dummy, missing_hfield, floating, coarse, clean)")

        # Tier 1B synthetic patterned image
        img = Image.new("RGB", (640, 360), (28, 42, 62))
        dr = ImageDraw.Draw(img)
        dr.rectangle([60, 180, 580, 320], fill=(135, 110, 82))
        dr.ellipse([240, 80, 400, 240], fill=(220, 175, 70))
        s_self = audit_visual_2d(img, img, is_cutaway=False)
        assert s_self["has_blueprint"] is True
        assert s_self["lab_palette_score"] >= 99.0, s_self
        assert abs(s_self["luminance_range_ratio"] - 1.0) < 0.01, s_self

        s_solo = audit_visual_2d(None, img, is_cutaway=False)
        assert s_solo["has_blueprint"] is False and s_solo["lab_palette_score"] is None
        print(f"  Tier 1B self-check: LAB={s_self['lab_palette_score']} lum_ratio={s_self['luminance_range_ratio']}")

        t2_self = None
        heatmap = None
        if not no_gpu:
            try:
                from visual_critic.gpu_critic import GpuVisionCritic

                critic = GpuVisionCritic("facebook/dinov2-base", "openai/clip-vit-base-patch32")
                t2_self, heatmap = critic.score_stage(
                    s_self["bp_roi"],
                    s_self["act_roi"],
                    [s_self["bp_roi"]],
                    ["stylized 3D game arena with golden hero statue and dramatic lighting"],
                    ["empty grey placeholder box"],
                )
                assert t2_self["dino_global_sim"] >= 0.99, t2_self
                assert t2_self["clip_image_sim"] >= 0.99, t2_self
                print(
                    f"  Tier 2 GPU self-check: DINO={t2_self['dino_global_sim']} CLIP={t2_self['clip_image_sim']}"
                )
            except ImportError as exc:
                print(f"  Tier 2 GPU self-check skipped (missing deps: {exc})")

        # Tier 3 contact sheet check (both blueprint and standalone modes)
        s_self_clean = {k: v for k, v in s_self.items() if k not in ("bp_roi", "act_roi")}
        stage_cfg = {"id": "selftest", "label": "SelfTest Arena"}
        rd = compute_composite_readiness(g_clean, s_self_clean, t2_self, defaults)
        sheet_bp = out_dir / "contact_sheet_bp.png"
        render_contact_sheet(
            "SelfTest", stage_cfg, img, img, heatmap, [("fp1: Front", img)], g_clean, s_self_clean, t2_self, rd, None, sheet_bp, defaults
        )
        assert Image.open(sheet_bp).size == (2560, 1600)

        s_solo_clean = {k: v for k, v in s_solo.items() if k not in ("bp_roi", "act_roi")}
        sheet_solo = out_dir / "contact_sheet_solo.png"
        render_contact_sheet(
            "SelfTest", stage_cfg, None, img, None, [("fp1: Front", img)], g_clean, s_solo_clean, None, rd, None, sheet_solo, defaults
        )
        assert Image.open(sheet_solo).size == (2560, 1600)
        write_blind_critic_prompt(out_dir, "SelfTest", ["selftest"])
        assert (out_dir / "blind_critic_prompt.md").is_file()
        print("  Tier 3 contact sheet & blind prompt: PASS (2560x1600)")

    print("[OK] visual_critic self-test passed.")
    return 0


def main(argv: list[str] | None = None, default_root: Path | None = None) -> int:
    root_default = (default_root or Path.cwd()).resolve()
    parser = argparse.ArgumentParser(description="Shared 3-tier visual cross-verification critic.")
    parser.add_argument("--project-root", type=Path, default=root_default, help="Host project root.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to docs/visual_blueprints/manifest.json.")
    parser.add_argument("--capture-dir", type=Path, help="Directory containing audit_<stage>_{qv,fp1..fp4}.png.")
    parser.add_argument("--out-dir", type=Path, help="Output directory for contact sheets and JSON/MD summaries.")
    parser.add_argument("--stage", nargs="*", help="Subset of stage IDs to audit.")
    parser.add_argument("--baseline", type=Path, help="Prior baseline JSON for delta computation.")
    parser.add_argument("--save-baseline", type=Path, help="Save summary JSON snapshot to this path.")
    parser.add_argument("--no-gpu", action="store_true", help="Skip Tier 2 GPU vision models.")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-calibration checks.")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test(args.no_gpu)

    project_root = args.project_root.resolve()
    manifest_path = (args.manifest or (project_root / "docs" / "visual_blueprints" / "manifest.json")).resolve()
    if not manifest_path.is_file():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    if not args.capture_dir or not args.out_dir:
        parser.error("--capture-dir and --out-dir are required unless --self-test is set")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_name = str(manifest.get("project_name", project_root.name))
    default_thresholds = manifest.get("default_thresholds", {})
    models_cfg = manifest.get("models", {})
    dino_id = str(models_cfg.get("dino", "facebook/dinov2-base"))
    clip_id = str(models_cfg.get("clip") or models_cfg.get("siglip") or "openai/clip-vit-base-patch32")

    all_stages = manifest.get("stages", [])
    selected = set(args.stage) if args.stage else {s["id"] for s in all_stages}
    stages = [s for s in all_stages if s["id"] in selected]
    if not stages:
        print(f"[ERROR] No matching stages for {args.stage}", file=sys.stderr)
        return 1

    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline and args.baseline.is_file() else None
    critic = None
    if not args.no_gpu:
        from visual_critic.gpu_critic import GpuVisionCritic

        critic = GpuVisionCritic(dino_id, clip_id)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for st in stages:
        sid = st["id"]
        print(f"\n[Audit] {project_name} :: {st['label']}...")
        t1a = audit_scene_geometry(project_root, st, default_thresholds)

        bp_path = _resolve_blueprint_path(project_root, st)
        bp_img = Image.open(bp_path).convert("RGB") if bp_path is not None else None

        qv_path = args.capture_dir / f"audit_{sid}_qv.png"
        if not qv_path.is_file():
            print(f"  [WARN] Missing quarter-view capture: {qv_path}", file=sys.stderr)
            continue
        act_img = Image.open(qv_path).convert("RGB")

        fp_imgs_labeled: list[tuple[str, Image.Image]] = []
        fp_imgs: list[Image.Image] = []
        for fc in st.get("player_eye_cams", []):
            fp_path = args.capture_dir / f"audit_{sid}_{fc['id']}.png"
            if fp_path.is_file():
                im = Image.open(fp_path).convert("RGB")
                fp_imgs_labeled.append((f"{fc['id']}: {fc['label']}", im))
                fp_imgs.append(im)

        t1b_full = audit_visual_2d(bp_img, act_img, bool(st.get("blueprint_is_cutaway", False)))
        bp_roi = t1b_full.pop("bp_roi")
        act_roi = t1b_full.pop("act_roi")

        t2 = None
        heatmap_img = None
        if critic is not None:
            t2, heatmap_img = critic.score_stage(
                bp_roi,
                act_roi,
                fp_imgs,
                st.get("positive_prompts", []),
                st.get("negative_prompts", []),
            )

        merged_th = {**default_thresholds, **st.get("thresholds", {})}
        readiness = compute_composite_readiness(t1a, t1b_full, t2, merged_th)
        base_entry = (baseline.get("stages", {}) if baseline else {}).get(sid)
        sheet_path = args.out_dir / f"contact_sheet_{sid}.png"
        render_contact_sheet(
            project_name,
            st,
            bp_img,
            act_img,
            heatmap_img,
            fp_imgs_labeled,
            t1a,
            t1b_full,
            t2,
            readiness,
            base_entry,
            sheet_path,
            merged_th,
        )

        results[sid] = {
            "label": st["label"],
            "has_blueprint": bp_img is not None,
            "blueprint_path": str(bp_path) if bp_path else None,
            "readiness": readiness,
            "tier1a": t1a,
            "tier1b": t1b_full,
            "tier2": t2,
            "contact_sheet": str(sheet_path),
            "qv_image": str(qv_path),
        }
        dino_s = t2["dino_global_sim"] if t2 and t2.get("dino_global_sim") is not None else "n/a"
        clip_s = t2["clip_image_sim"] if t2 and t2.get("clip_image_sim") is not None else "n/a"
        qv_s = f"{t2['clip_qv_aesthetic_margin']:+.4f}" if t2 else "skip"
        fp_s = f"{t2['clip_fp_aesthetic_margin']:+.4f}" if t2 else "skip"
        lab_s = f"{t1b_full['lab_palette_score']:.1f}" if t1b_full.get("lab_palette_score") is not None else "n/a"
        print(
            f"  readiness={readiness:.1f} | T1A={'PASS' if t1a['pass'] else 'FAIL'} {t1a['defects']} | "
            f"LAB={lab_s} | DINO={dino_s} | CLIP={clip_s} | QV={qv_s} | FP={fp_s}"
        )

    payload = {
        "version": 1,
        "project_name": project_name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "capture_dir": str(args.capture_dir),
        "out_dir": str(args.out_dir),
        "models": {"dino": dino_id, "clip": clip_id} if critic is not None else None,
        "stages": results,
    }
    summary_json = args.out_dir / "audit_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_summary_md(args.out_dir, project_name, results, baseline)
    write_blind_critic_prompt(
        args.out_dir,
        project_name,
        list(results.keys()),
        rubric=manifest.get("blind_rubric"),
        min_avg=float(default_thresholds.get("min_blind_rubric_avg", 8.0)),
        min_floor=float(default_thresholds.get("min_blind_rubric_floor", 7.0)),
    )

    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[OK] Saved baseline snapshot to {args.save_baseline}")

    print(f"[OK] Audit summary written to {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
