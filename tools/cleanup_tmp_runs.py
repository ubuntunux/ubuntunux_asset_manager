#!/usr/bin/env python3
"""Prune old timestamped verification/playtest directories under <repo>/tmp/."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_MAX_RUNS = 20
DEFAULT_MAX_MB = 500.0
DEFAULT_MAX_AGE_DAYS = 7.0
DEFAULT_MIN_KEEP = 1
BYTES_PER_MB = 1024 * 1024
SECONDS_PER_DAY = 86400.0
RUN_DIR_PATTERN = re.compile(r"^(\d{8}_\d{6})_.+")
_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in files:
            fp = root_path / name
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                continue
    return total


def parse_run_timestamp(name: str, path: Path) -> float:
    match = RUN_DIR_PATTERN.match(name)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S").timestamp()
        except ValueError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def sanitize_tag(tag: str) -> str:
    cleaned = _SAFE_TAG_RE.sub("_", tag.strip()).strip("._-")
    return cleaned or "run"


def create_timestamped_run_dir(
    tmp_root: Path,
    tag: str,
    now_dt: Optional[datetime] = None,
) -> Path:
    tmp_root.mkdir(parents=True, exist_ok=True)
    dt = datetime.now() if now_dt is None else now_dt
    stamp = dt.strftime("%Y%m%d_%H%M%S")
    safe_tag = sanitize_tag(tag)
    base_name = f"{stamp}_{safe_tag}"
    candidate = tmp_root / base_name
    suffix = 1
    while candidate.exists():
        candidate = tmp_root / f"{base_name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / BYTES_PER_MB:.1f} MB"


def cleanup_tmp_runs(
    tmp_root: Path,
    max_runs: int = DEFAULT_MAX_RUNS,
    max_mb: float = DEFAULT_MAX_MB,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    min_keep: int = DEFAULT_MIN_KEEP,
    exclude_names: Iterable[str] = (),
    dry_run: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    if not tmp_root.is_dir():
        return {
            "removed": [],
            "removed_bytes": 0,
            "kept": 0,
            "kept_bytes": 0,
            "dry_run": dry_run,
        }

    current_ts = time.time() if now_ts is None else now_ts
    excluded = set(exclude_names)
    keep_floor = max(0, min_keep)
    max_bytes = max_mb * BYTES_PER_MB if max_mb > 0 else 0.0
    max_age_sec = max_age_days * SECONDS_PER_DAY if max_age_days > 0 else 0.0

    # Collect only direct child directories matching YYYYMMDD_HHMMSS_<tag> (never symlinks).
    runs: List[Tuple[float, str, Path, int]] = []
    for child in tmp_root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        if not RUN_DIR_PATTERN.match(child.name):
            continue
        ts = parse_run_timestamp(child.name, child)
        size = dir_size_bytes(child)
        runs.append((ts, child.name, child, size))

    # Sort newest-first so deletions are evaluated from oldest to newest.
    runs.sort(key=lambda item: (item[0], item[1]), reverse=True)

    kept_entries: List[Tuple[float, str, Path, int]] = list(runs)
    removed_entries: List[Tuple[float, str, Path, int, str]] = []

    def try_remove(index: int, reason: str) -> bool:
        entry = kept_entries[index]
        if entry[1] in excluded or len(kept_entries) <= keep_floor:
            return False
        kept_entries.pop(index)
        removed_entries.append((entry[0], entry[1], entry[2], entry[3], reason))
        return True

    # 1. Age cutoff
    if max_age_sec > 0:
        for idx in range(len(kept_entries) - 1, -1, -1):
            ts = kept_entries[idx][0]
            if (current_ts - ts) > max_age_sec:
                try_remove(idx, "age")

    # 2. Count cap
    if max_runs > 0:
        while len(kept_entries) > max_runs:
            removed_any = False
            for idx in range(len(kept_entries) - 1, -1, -1):
                if try_remove(idx, "count"):
                    removed_any = True
                    break
            if not removed_any:
                break

    # 3. Total size cap
    if max_bytes > 0:
        total_bytes = sum(e[3] for e in kept_entries)
        while total_bytes > max_bytes and len(kept_entries) > keep_floor:
            removed_any = False
            for idx in range(len(kept_entries) - 1, -1, -1):
                size = kept_entries[idx][3]
                if try_remove(idx, "size"):
                    total_bytes -= size
                    removed_any = True
                    break
            if not removed_any:
                break

    removed_info: List[Dict[str, Any]] = []
    removed_bytes = 0
    for _, name, path, size, reason in removed_entries:
        if not dry_run:
            shutil.rmtree(path, ignore_errors=False)
        removed_bytes += size
        removed_info.append({"name": name, "bytes": size, "reason": reason})

    kept_bytes = sum(e[3] for e in kept_entries)
    return {
        "removed": removed_info,
        "removed_bytes": removed_bytes,
        "kept": len(kept_entries),
        "kept_bytes": kept_bytes,
        "dry_run": dry_run,
    }


def format_cleanup_summary(result: Dict[str, Any], prefix: str = "[Cleanup]") -> str:
    removed = result["removed"]
    action = "Would remove" if result["dry_run"] else "Removed"
    return (
        f"{prefix} {action} {len(removed)} old run(s), freed {format_mb(result['removed_bytes'])} "
        f"(kept {result['kept']} run(s), {format_mb(result['kept_bytes'])})."
    )


def _create_dummy_run(root: Path, name: str, size_bytes: int) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "data.bin").write_bytes(b"\x00" * size_bytes)
    return d


def run_self_test() -> int:
    now_dt = datetime(2026, 12, 22, 23, 30, 0)
    now_ts = now_dt.timestamp()
    one_mb = BYTES_PER_MB

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "tmp"
        ext = Path(td) / "external"
        root.mkdir()
        ext.mkdir()
        ext_file = ext / "secret.bin"
        ext_file.write_bytes(b"\x01" * (2 * one_mb))

        # Unrelated files, non-timestamped dirs, and symlinks must never be deleted or followed.
        notes = root / "notes.txt"
        notes.write_text("keep me", encoding="utf-8")
        latest_dir = root / "latest"
        latest_dir.mkdir()
        (latest_dir / "keep.txt").write_text("keep", encoding="utf-8")
        custom_dir = root / "custom_dir"
        custom_dir.mkdir()
        (custom_dir / "keep.txt").write_text("keep", encoding="utf-8")
        symlink_run = root / "20200101_000000_symlink"
        os.symlink(ext, symlink_run)

        _create_dummy_run(root, "20261201_100000_old", one_mb)
        _create_dummy_run(root, "20261220_100000_a", 2 * one_mb)
        _create_dummy_run(root, "20261221_100000_b", 2 * one_mb)
        _create_dummy_run(root, "20261222_100000_c", 2 * one_mb)
        _create_dummy_run(root, "20261222_230000_d", 2 * one_mb)

        # Dry-run previews exact removals without deleting.
        dry = cleanup_tmp_runs(
            root,
            max_runs=3,
            max_mb=10.0,
            max_age_days=7.0,
            min_keep=1,
            dry_run=True,
            now_ts=now_ts,
        )
        assert dry["removed"] == [
            {"name": "20261201_100000_old", "bytes": one_mb, "reason": "age"},
            {"name": "20261220_100000_a", "bytes": 2 * one_mb, "reason": "count"},
        ], dry
        assert (root / "20261201_100000_old").is_dir()

        # Actual run with age + count rules.
        res1 = cleanup_tmp_runs(
            root,
            max_runs=3,
            max_mb=10.0,
            max_age_days=7.0,
            min_keep=1,
            now_ts=now_ts,
        )
        assert [(r["name"], r["reason"]) for r in res1["removed"]] == [
            ("20261201_100000_old", "age"),
            ("20261220_100000_a", "count"),
        ], res1
        assert res1["kept"] == 3
        assert notes.is_file() and latest_dir.is_dir() and custom_dir.is_dir()
        assert symlink_run.is_symlink() and ext_file.is_file()

        # Size cap respects exclude_names and min_keep.
        res2 = cleanup_tmp_runs(
            root,
            max_runs=10,
            max_mb=3.5,
            max_age_days=365.0,
            min_keep=1,
            exclude_names={"20261221_100000_b"},
            now_ts=now_ts,
        )
        removed_names = [r["name"] for r in res2["removed"]]
        assert "20261221_100000_b" not in removed_names, res2
        assert "20261222_100000_c" in removed_names, res2
        assert all(r["reason"] == "size" for r in res2["removed"]), res2
        assert (root / "20261221_100000_b").is_dir()

        # Size cap smaller than a single run still preserves min_keep.
        res3 = cleanup_tmp_runs(
            root,
            max_runs=10,
            max_mb=0.1,
            max_age_days=365.0,
            min_keep=1,
            now_ts=now_ts,
        )
        assert res3["kept"] == 1, res3

        # Timestamped run dir creation and same-second collision handling.
        d1 = create_timestamped_run_dir(root, "full / smoke", now_dt=now_dt)
        d2 = create_timestamped_run_dir(root, "full / smoke", now_dt=now_dt)
        assert RUN_DIR_PATTERN.match(d1.name), d1.name
        assert RUN_DIR_PATTERN.match(d2.name), d2.name
        assert d1 != d2 and d1.is_dir() and d2.is_dir()

    print("OK: cleanup_tmp_runs self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean up old timestamped verification/playtest directories under tmp/"
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=Path.cwd() / "tmp",
        help="Target tmp directory (default: <cwd>/tmp)",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=DEFAULT_MAX_RUNS,
        help=f"Max runs to keep (0=unlimited, default: {DEFAULT_MAX_RUNS})",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=DEFAULT_MAX_MB,
        help=f"Max total size in MB (0=unlimited, default: {DEFAULT_MAX_MB})",
    )
    parser.add_argument(
        "--max-age-days",
        type=float,
        default=DEFAULT_MAX_AGE_DAYS,
        help=f"Max age in days (0=unlimited, default: {DEFAULT_MAX_AGE_DAYS})",
    )
    parser.add_argument(
        "--min-keep",
        type=int,
        default=DEFAULT_MIN_KEEP,
        help=f"Minimum runs to always keep (default: {DEFAULT_MIN_KEEP})",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Run directory name to exclude (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview deletions without removing anything",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit cleanup report as JSON",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run unit self-test in a temporary directory",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    result = cleanup_tmp_runs(
        tmp_root=args.tmp_dir,
        max_runs=args.max_runs,
        max_mb=args.max_mb,
        max_age_days=args.max_age_days,
        min_keep=args.min_keep,
        exclude_names=args.exclude,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_cleanup_summary(result))
        for item in result["removed"]:
            print(f"  - {item['name']} ({format_mb(item['bytes'])}, reason={item['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
