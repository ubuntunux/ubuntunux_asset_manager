#!/usr/bin/env python3
"""Integrated verification runner for ubuntunux_asset_manager with tmp/ archiving."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_TMP_ROOT = REPO_ROOT / "tmp"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cleanup_tmp_runs as retention  # noqa: E402


@dataclass
class StepResult:
    name: str
    command: List[str]
    cwd: str
    exit_code: int
    elapsed_ms: float
    log_path: str
    ok: bool


def run_step(
    name: str,
    cmd: List[str],
    cwd: Path,
    logs_dir: Path,
    stdout_file: Optional[Path] = None,
) -> StepResult:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{name}.log"
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    combined = proc.stdout
    if proc.stderr:
        combined = f"{combined}\n--- STDERR ---\n{proc.stderr}" if combined else proc.stderr
    log_path.write_text(combined, encoding="utf-8")
    if stdout_file is not None:
        stdout_file.parent.mkdir(parents=True, exist_ok=True)
        stdout_file.write_text(proc.stdout, encoding="utf-8")
    ok = proc.returncode == 0
    status = "PASS" if ok else f"FAIL(exit={proc.returncode})"
    print(f"[{status}] {name} ({elapsed_ms:.1f} ms)", flush=True)
    if not ok:
        tail = "\n".join(combined.splitlines()[-25:])
        if tail:
            print(tail, flush=True)
    return StepResult(
        name=name,
        command=cmd,
        cwd=str(cwd),
        exit_code=proc.returncode,
        elapsed_ms=round(elapsed_ms, 2),
        log_path=str(log_path),
        ok=ok,
    )


def build_steps(
    profile: str,
    run_dir: Path,
    include_static: bool,
    force_build: bool,
) -> List[Tuple[str, List[str], Path, Optional[Path]]]:
    steps: List[Tuple[str, List[str], Path, Optional[Path]]] = []
    forge_cli = REPO_ROOT / "target" / "release" / "forge_cli"

    if include_static:
        steps.extend(
            [
                ("fmt", ["cargo", "fmt", "--all", "--", "--check"], REPO_ROOT, None),
                (
                    "clippy",
                    ["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"],
                    REPO_ROOT,
                    None,
                ),
                ("test", ["cargo", "test", "--workspace"], REPO_ROOT, None),
            ]
        )

    need_build = force_build or not forge_cli.is_file()
    if need_build:
        steps.append(
            ("build_release", ["cargo", "build", "--release", "--workspace"], REPO_ROOT, None)
        )

    steps.extend(
        [
            (
                "blender_addon_unittest",
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "blender_addon_v2/tests",
                    "-t",
                    ".",
                ],
                REPO_ROOT,
                None,
            ),
            (
                "audio_dsp_unittest",
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "tools/audio/tests",
                    "-t",
                    "tools/audio",
                ],
                REPO_ROOT,
                None,
            ),
            (
                "visual_critic_unittest",
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "tools/visual_critic/tests",
                    "-t",
                    "tools",
                ],
                REPO_ROOT,
                None,
            ),
            (
                "forge_verify_golden",
                [str(forge_cli), "verify-golden", "--spec-dir", "spec"],
                REPO_ROOT,
                run_dir / "forge_golden.json",
            ),
            (
                "verify_cross_lang",
                [
                    sys.executable,
                    str(REPO_ROOT / "spec" / "verify_cross_lang.py"),
                    "--spec-dir",
                    "spec",
                ],
                REPO_ROOT,
                run_dir / "cross_lang.json",
            ),
            (
                "forge_mcp_verify_dual",
                [
                    str(forge_cli),
                    "mcp",
                    "--call-tool",
                    "shader.verify",
                    "--args-json",
                    '{"shaders_dir":"shaders"}',
                ],
                REPO_ROOT,
                run_dir / "mcp_verify_dual.json",
            ),
        ]
    )

    if profile == "full":
        steps.extend(
            [
                (
                    "forge_cook_shd_suite",
                    [
                        str(forge_cli),
                        "cook-shd",
                        "--suite-dir",
                        "shaders",
                        "--out-dir",
                        str(run_dir / "cooked_shaders"),
                    ],
                    REPO_ROOT,
                    run_dir / "cook_shd_suite.json",
                ),
                (
                    "sc_pipeline_self_test",
                    [sys.executable, str(REPO_ROOT / "tools" / "audio" / "sc_pipeline.py"), "--self-test"],
                    REPO_ROOT,
                    None,
                ),
            ]
        )

    return steps


def run_self_test() -> int:
    retention.run_self_test()
    fake_dir = REPO_ROOT / "tmp" / "20261227_000000_selftest"
    quick_names = [s[0] for s in build_steps("quick", fake_dir, False, False)]
    full_names = [s[0] for s in build_steps("full", fake_dir, True, True)]
    assert "blender_addon_unittest" in quick_names and "audio_dsp_unittest" in quick_names, quick_names
    assert "visual_critic_unittest" in quick_names, quick_names
    assert "forge_verify_golden" in quick_names and "verify_cross_lang" in quick_names, quick_names
    assert "forge_mcp_verify_dual" in quick_names, quick_names
    assert "sc_pipeline_self_test" not in quick_names and "forge_cook_shd_suite" not in quick_names, quick_names
    assert "fmt" in full_names and "clippy" in full_names and "test" in full_names, full_names
    assert "forge_cook_shd_suite" in full_names and "sc_pipeline_self_test" in full_names, full_names
    print("OK: verify_asset_manager self-test passed.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ubuntunux_asset_manager checks and archive outputs under tmp/<YYYYMMDD_HHMMSS>_<tag>/."
    )
    parser.add_argument("--profile", choices=("quick", "full"), default="full")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--max-runs", type=int, default=retention.DEFAULT_MAX_RUNS)
    parser.add_argument("--max-tmp-mb", type=float, default=retention.DEFAULT_MAX_MB)
    parser.add_argument("--max-tmp-days", type=float, default=retention.DEFAULT_MAX_AGE_DAYS)
    parser.add_argument("--min-keep", type=int, default=retention.DEFAULT_MIN_KEEP)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if args.cleanup:
        res = retention.cleanup_tmp_runs(
            tmp_root=DEFAULT_TMP_ROOT,
            max_runs=args.max_runs,
            max_mb=args.max_tmp_mb,
            max_age_days=args.max_tmp_days,
            min_keep=args.min_keep,
            dry_run=args.dry_run,
        )
        print(retention.format_cleanup_summary(res))
        return 0

    tag = args.tag or args.profile
    is_managed_tmp = args.out_dir is None
    if is_managed_tmp:
        run_dir = retention.create_timestamped_run_dir(DEFAULT_TMP_ROOT, tag)
    else:
        run_dir = args.out_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

    logs_dir = run_dir / "logs"
    steps = build_steps(args.profile, run_dir, args.static, args.build)
    results: List[StepResult] = []
    cleanup_result: Optional[Dict[str, object]] = None
    t_start = time.monotonic()

    print(f"[VerifyAssetManager] profile={args.profile} out_dir={run_dir}", flush=True)
    try:
        for name, cmd, cwd, stdout_file in steps:
            res = run_step(name, cmd, cwd, logs_dir, stdout_file)
            results.append(res)
            if not res.ok:
                break
    finally:
        if is_managed_tmp and not args.no_cleanup:
            cleanup_result = retention.cleanup_tmp_runs(
                tmp_root=DEFAULT_TMP_ROOT,
                max_runs=args.max_runs,
                max_mb=args.max_tmp_mb,
                max_age_days=args.max_tmp_days,
                min_keep=args.min_keep,
                exclude_names={run_dir.name},
            )
            if cleanup_result["removed"]:
                print(retention.format_cleanup_summary(cleanup_result), flush=True)

        total_ms = round((time.monotonic() - t_start) * 1000.0, 2)
        all_ok = len(results) == len(steps) and all(r.ok for r in results)
        summary = {
            "repo": "ubuntunux_asset_manager",
            "profile": args.profile,
            "run_dir": str(run_dir),
            "passed": all_ok,
            "steps_executed": len(results),
            "steps_total": len(steps),
            "total_elapsed_ms": total_ms,
            "steps": [asdict(r) for r in results],
            "cleanup": cleanup_result,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[VerifyAssetManager] {'PASS' if all_ok else 'FAIL'} "
            f"({len(results)}/{len(steps)} steps, {total_ms:.1f} ms) -> {run_dir / 'summary.json'}",
            flush=True,
        )

    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
