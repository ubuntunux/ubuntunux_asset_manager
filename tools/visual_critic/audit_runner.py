#!/usr/bin/env python3
"""Unified one-command headless capture + 3-tier visual critic runner."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cleanup_tmp_runs as retention  # noqa: E402

HOST_VENV_FALLBACKS = (
    Path("/mnt/Workspace/StoneAge/.venv-audio/bin/python"),
)


def build_shots_payload(stage_cfg: dict[str, Any], default_warmup: int = 4) -> list[dict[str, Any]]:
    sid = stage_cfg["id"]
    qv = stage_cfg["quarterview_cam"]
    shots: list[dict[str, Any]] = [
        {
            "file": f"audit_{sid}_qv.png",
            "pos": qv["pos"],
            "look": qv["look"],
            "fov": float(qv.get("fov", 55.0)),
            "warmup_frames": int(qv.get("warmup_frames", default_warmup)),
        }
    ]
    for fc in stage_cfg.get("player_eye_cams", []):
        shots.append(
            {
                "file": f"audit_{sid}_{fc['id']}.png",
                "pos": fc["pos"],
                "look": fc["look"],
                "fov": float(fc.get("fov", 60.0)),
                "warmup_frames": int(fc.get("warmup_frames", default_warmup)),
            }
        )
    return shots


def build_capture_command(
    bin_path: Path,
    stage_cfg: dict[str, Any],
    shots_json: Path,
    capture_dir: Path,
    capture_cfg: dict[str, Any],
) -> list[str]:
    width = int(capture_cfg.get("width", 1280))
    height = int(capture_cfg.get("height", 720))
    cmd = [
        str(bin_path),
        "--mode",
        "headless",
        "--scene",
        str(stage_cfg["scene_path"]),
        "--no-hud",
        "--width",
        str(width),
        "--height",
        str(height),
        "--capture-shots",
        str(shots_json),
        "--out-dir",
        str(capture_dir),
    ]
    for arg in capture_cfg.get("extra_args", []):
        cmd.append(str(arg))
    for arg in stage_cfg.get("capture_extra_args", []):
        cmd.append(str(arg))
    return cmd


def resolve_binary(project_root: Path, capture_cfg: dict[str, Any]) -> Path | None:
    if capture_cfg.get("binary"):
        cand = (project_root / str(capture_cfg["binary"])).resolve()
        return cand if cand.is_file() else None
    cabal_bin = capture_cfg.get("cabal_bin")
    if cabal_bin:
        proc = subprocess.run(
            ["cabal", "list-bin", str(cabal_bin)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines and Path(lines[-1]).is_file():
                return Path(lines[-1]).resolve()
        # Fallback: scan dist-newstyle
        dist_dir = project_root / "dist-newstyle"
        if dist_dir.is_dir():
            matches = sorted(
                (p for p in dist_dir.rglob(str(cabal_bin)) if p.is_file() and os.access(p, os.X_OK)),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return matches[0].resolve()
    return None


def _python_has_gpu_deps(python_exe: Path) -> bool:
    if not python_exe.is_file() and python_exe.name != "python3":
        return False
    proc = subprocess.run(
        [str(python_exe), "-c", "import torch, transformers, numpy, PIL, scipy"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def resolve_critic_python(project_root: Path, no_gpu: bool) -> tuple[str, bool]:
    if no_gpu:
        return sys.executable, True
    candidates: list[Path] = []
    env_py = os.environ.get("UBX_VISUAL_PYTHON")
    if env_py:
        candidates.append(Path(env_py))
    candidates.extend(
        [
            Path(sys.executable),
            project_root / ".venv-visual" / "bin" / "python",
            project_root / ".venv" / "bin" / "python",
            *HOST_VENV_FALLBACKS,
        ]
    )
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if _python_has_gpu_deps(cand):
            return key, False
    print("[WARN] No Python interpreter with torch+transformers+numpy+PIL+scipy found; falling back to --no-gpu.")
    return sys.executable, True


def _run_self_test() -> int:
    stage = {
        "id": "arena",
        "scene_path": "assets/scenes/arena.scene",
        "quarterview_cam": {"pos": [10, 12, -10], "look": [0, 1, 0], "fov": 55},
        "player_eye_cams": [{"id": "fp1", "label": "Front", "pos": [0, 2, -6], "look": [0, 1, 0], "fov": 65}],
    }
    shots = build_shots_payload(stage, default_warmup=4)
    assert len(shots) == 2 and shots[0]["file"] == "audit_arena_qv.png" and shots[1]["file"] == "audit_arena_fp1.png"
    cmd = build_capture_command(
        Path("/bin/game"), stage, Path("/tmp/s.json"), Path("/tmp/out"), {"width": 1280, "height": 720, "extra_args": ["--skip-cutscene"]}
    )
    assert "--no-hud" in cmd and "--capture-shots" in cmd and "--skip-cutscene" in cmd
    print("[OK] audit_runner self-test passed.")
    return 0


def main(argv: list[str] | None = None, default_root: Path | None = None) -> int:
    root_default = (default_root or Path.cwd()).resolve()
    parser = argparse.ArgumentParser(description="Capture & score project scenes with shared visual_critic.")
    parser.add_argument("--project-root", type=Path, default=root_default)
    parser.add_argument("--manifest", type=Path, default=None)
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--all", action="store_true", help="Audit all stages in manifest.")
    group.add_argument("--stage", nargs="+", help="Audit specific stage ID(s).")
    parser.add_argument("--build", action="store_true", help="Run manifest capture.build_cmd before capturing.")
    parser.add_argument("--reuse-capture", type=Path, help="Skip engine launch and score an existing capture dir.")
    parser.add_argument("--out-dir", type=Path, help="Output directory (defaults to <capture_dir>/visual_critic).")
    parser.add_argument("--baseline", type=Path, help="Baseline JSON for delta calculation.")
    parser.add_argument("--save-baseline", type=Path, help="Save audit summary JSON snapshot as baseline.")
    parser.add_argument("--no-gpu", action="store_true", help="Skip Tier 2 GPU vision models.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    project_root = args.project_root.resolve()
    manifest_path = (args.manifest or (project_root / "docs" / "visual_blueprints" / "manifest.json")).resolve()
    if not manifest_path.is_file():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_stages = manifest.get("stages", [])
    stage_map = {s["id"]: s for s in all_stages}
    all_ids = [s["id"] for s in all_stages]
    stage_ids = args.stage if args.stage else all_ids
    unknown = [s for s in stage_ids if s not in stage_map]
    if unknown:
        print(f"[ERROR] Unknown stage ID(s): {unknown}. Valid: {all_ids}", file=sys.stderr)
        return 1

    capture_cfg = manifest.get("capture", {})
    tmp_root = project_root / "tmp"

    if args.reuse_capture:
        capture_dir = args.reuse_capture.resolve()
        if not capture_dir.is_dir():
            print(f"[ERROR] Capture dir not found: {capture_dir}", file=sys.stderr)
            return 1
    else:
        if args.build and capture_cfg.get("build_cmd"):
            build_cmd = [str(x) for x in capture_cfg["build_cmd"]]
            print(f"[Build] {' '.join(build_cmd)}")
            rc = subprocess.run(build_cmd, cwd=str(project_root)).returncode
            if rc != 0:
                return rc

        bin_path = resolve_binary(project_root, capture_cfg)
        if bin_path is None:
            print("[ERROR] Capture binary not found. Pass --build or verify manifest.capture.", file=sys.stderr)
            return 1

        tag = "visual_audit" if len(stage_ids) == len(all_ids) else f"visual_audit_{'_'.join(stage_ids)}"
        capture_dir = retention.create_timestamped_run_dir(tmp_root, tag)
        default_warmup = int(capture_cfg.get("warmup_frames", 4))

        for sid in stage_ids:
            st = stage_map[sid]
            shots = build_shots_payload(st, default_warmup=default_warmup)
            with tempfile.NamedTemporaryFile(mode="w", suffix=f"_{sid}.json", delete=False, encoding="utf-8") as tf:
                json.dump(shots, tf, indent=2, ensure_ascii=False)
                shots_path = Path(tf.name)
            try:
                cmd = build_capture_command(bin_path, st, shots_path, capture_dir, capture_cfg)
                print(f"[Capture:{sid}] {' '.join(cmd)}")
                rc = subprocess.run(cmd, cwd=str(project_root)).returncode
                if rc != 0:
                    print(f"[ERROR] Capture failed for stage '{sid}' (exit={rc})", file=sys.stderr)
                    return rc
            finally:
                shots_path.unlink(missing_ok=True)

    critic_py, effective_no_gpu = resolve_critic_python(project_root, args.no_gpu)
    out_dir = args.out_dir.resolve() if args.out_dir else (capture_dir / "visual_critic")
    critic_script = SCRIPT_DIR / "critic_cli.py"
    critic_cmd = [
        critic_py,
        str(critic_script),
        "--project-root",
        str(project_root),
        "--manifest",
        str(manifest_path),
        "--capture-dir",
        str(capture_dir),
        "--out-dir",
        str(out_dir),
        "--stage",
        *stage_ids,
    ]
    if args.baseline:
        critic_cmd.extend(["--baseline", str(args.baseline)])
    if args.save_baseline:
        critic_cmd.extend(["--save-baseline", str(args.save_baseline)])
    if effective_no_gpu:
        critic_cmd.append("--no-gpu")

    print(f"[Critic] {' '.join(critic_cmd)}")
    rc = subprocess.run(critic_cmd, cwd=str(project_root)).returncode

    if not args.reuse_capture and tmp_root.is_dir():
        retention.cleanup_tmp_runs(tmp_root, exclude_names={capture_dir.name})

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
