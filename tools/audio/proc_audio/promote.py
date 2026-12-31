"""Safe promotion gate from tmp/audio_studio/ into resources/externals/sounds/ & resources.txt."""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any, Dict, List

import numpy as np
from scipy import signal

from .io_ogg import read_audio, write_audio
from .mastering import audit_audio, master_audio

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
SOUNDS_DIR = os.path.join(REPO_ROOT, "resources", "externals", "sounds")
BANKS_DIR = os.path.join(REPO_ROOT, "resources", "sound_banks")
MANIFEST_PATH = os.path.join(REPO_ROOT, "resources", "resources.txt")

CATEGORY_TARGETS: Dict[str, Dict[str, Any]] = {
    "ambient": {"channels": 2, "target_lufs": -22.0, "peak_db": -1.5},
    "creature": {"channels": 1, "target_lufs": -16.0, "peak_db": -1.5},
    "vocal": {"channels": 1, "target_lufs": -16.0, "peak_db": -1.5},
    "sfx": {"channels": 1, "target_lufs": -15.0, "peak_db": -1.5},
    "ui": {"channels": 2, "target_lufs": -18.0, "peak_db": -1.5},
}


def _safe_join(root: str, rel_path: str) -> str:
    clean = rel_path.replace("\\", "/").lstrip("/")
    if ".." in clean.split("/"):
        raise ValueError(f"Path traversal forbidden: '{rel_path}'")
    full = os.path.abspath(os.path.join(root, clean))
    if not full.startswith(os.path.abspath(root) + os.sep):
        raise ValueError(f"Target escapes root '{root}': '{rel_path}'")
    return full


def resolve_project_audio_paths(project_root: str | None = None) -> tuple[str, str, str | None]:
    """Resolve `(sounds_dir, banks_dir, manifest_path)` for any project root (ADR-012 aware)."""
    root = os.path.abspath(project_root) if project_root else os.getcwd()
    layer_file = os.path.join(root, "asset_layer.json")
    if os.path.isfile(layer_file):
        sounds_dir = os.path.join(root, "assets", "audio")
        banks_dir = os.path.join(root, "assets", "audio")
        return sounds_dir, banks_dir, None
    sounds_dir = os.path.join(root, "resources", "externals", "sounds")
    banks_dir = os.path.join(root, "resources", "sound_banks")
    manifest = os.path.join(root, "resources", "resources.txt")
    return sounds_dir, banks_dir, (manifest if os.path.isfile(manifest) else None)


def _update_resources_manifest(entries: List[str], manifest_path: str | None = None) -> List[str]:
    target = manifest_path or MANIFEST_PATH
    if not target or not os.path.isfile(target):
        return []
    with open(target, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\r\n") for ln in fh]
    existing = set(ln.strip() for ln in lines if ln.strip())
    added = [e for e in entries if e not in existing]
    if not added:
        return []
    lines.extend(added)
    tmp_path = target + f".{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp_path, target)
    return added


def _update_sound_bank(bank_rel_path: str, audio_name_no_ext: str, banks_dir: str | None = None) -> str:
    root_banks = banks_dir or BANKS_DIR
    bank_path = _safe_join(root_banks, bank_rel_path)
    os.makedirs(os.path.dirname(bank_path), exist_ok=True)
    if os.path.isfile(bank_path):
        with open(bank_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = {"_audio_names": []}
    names: List[str] = list(data.get("_audio_names", []))
    if audio_name_no_ext not in names:
        names.append(audio_name_no_ext)
        data["_audio_names"] = names
        tmp_path = bank_path + f".{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, bank_path)
    return bank_path


def promote_audio(
    src_audio: str,
    rel_sound_path: str,
    category: str = "sfx",
    is_loop: bool = False,
    target_lufs: float | None = None,
    channels_override: int | None = None,
    bank_rel_path: str | None = None,
    update_manifest: bool = True,
    ogg_quality: float = 0.82,
    audit_profile: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    project_root: str | None = None,
) -> Dict[str, Any]:
    """Validate, normalize to engine spec, and atomically promote an audio asset."""
    if category not in CATEGORY_TARGETS:
        raise ValueError(f"Unknown category '{category}'. Expected one of: {', '.join(CATEGORY_TARGETS)}")
    sounds_dir, banks_dir, manifest_path = resolve_project_audio_paths(project_root)
    rel_clean = rel_sound_path.replace("\\", "/").lstrip("/")
    if not rel_clean.lower().endswith(".ogg"):
        raise ValueError(f"Promoted sound must end with .ogg, got '{rel_sound_path}'")
    dest_path = _safe_join(sounds_dir, rel_clean)

    spec = CATEGORY_TARGETS[category]
    eff_ch = int(channels_override if channels_override is not None else spec["channels"])
    eff_lufs = float(target_lufs if target_lufs is not None else spec["target_lufs"])
    peak_db = float(spec["peak_db"])

    audio, sr = read_audio(src_audio)
    arr = audio.astype(np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]

    # Resample to engine standard 44100 Hz if needed.
    target_sr = 44100
    if sr != target_sr:
        g = math.gcd(int(sr), target_sr)
        arr = signal.resample_poly(arr, target_sr // g, int(sr) // g, axis=0)
        sr = target_sr

    # Enforce category channel count (3D one-shots mono, ambient stereo).
    if arr.shape[1] != eff_ch:
        if eff_ch == 1:
            arr = np.mean(arr, axis=1, keepdims=True)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, eff_ch, axis=1)
        else:
            arr = arr[:, :eff_ch]

    mastered = master_audio(arr, sr=sr, target_lufs=eff_lufs, peak_limit_db=peak_db)

    # Encode & post-codec audit in temp dir before touching production paths.
    with tempfile.TemporaryDirectory(prefix="stoneage_promote_") as td:
        staged_ogg = os.path.join(td, "staged.ogg")
        write_audio(staged_ogg, mastered, sr=sr, ogg_quality=ogg_quality)
        rep = audit_audio(staged_ogg, is_loop=is_loop, target_lufs=eff_lufs, profile=audit_profile)
        ok = bool(rep["ok"])
        if not ok and not force:
            return {
                "ok": False,
                "promoted": False,
                "dry_run": dry_run,
                "dest_path": dest_path,
                "error": "Post-codec audit failed",
                "audit": rep,
            }
        if dry_run:
            return {
                "ok": ok,
                "promoted": False,
                "dry_run": True,
                "dest_path": dest_path,
                "channels": eff_ch,
                "sr": sr,
                "target_lufs": eff_lufs,
                "audit": rep,
            }

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        write_audio(dest_path, mastered, sr=sr, ogg_quality=ogg_quality)

    manifest_entries = [f"resources/externals/sounds/{rel_clean}"]
    bank_path = None
    if bank_rel_path:
        audio_name_no_ext = os.path.splitext(rel_clean)[0]
        bank_path = _update_sound_bank(bank_rel_path, audio_name_no_ext, banks_dir=banks_dir)
        manifest_entries.append(f"resources/sound_banks/{bank_rel_path.replace(chr(92), '/').lstrip('/')}")

    added_manifest: List[str] = []
    if update_manifest and manifest_path:
        added_manifest = _update_resources_manifest(manifest_entries, manifest_path=manifest_path)

    return {
        "ok": ok,
        "promoted": True,
        "dry_run": False,
        "dest_path": dest_path,
        "bank_path": bank_path,
        "manifest_added": added_manifest,
        "channels": eff_ch,
        "sr": sr,
        "target_lufs": eff_lufs,
        "audit": rep,
    }
