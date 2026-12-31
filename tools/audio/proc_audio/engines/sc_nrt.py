"""SuperCollider NRT layer engine backed by cached SynthDefs and fast scsynth -N."""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict

import numpy as np

from ..io_ogg import read_audio
from ..sc_backend import (
    REPO_ROOT,
    compile_sc_defs,
    lint_sc_source,
    render_sc_synthdef,
    run_legacy_sclang_nrt,
)


def resolve_scd_path(raw_path: str) -> str:
    """Resolve an .scd path relative to cwd, repo root, or canonical source_assets dirs."""
    if os.path.isabs(raw_path) and os.path.isfile(raw_path):
        return raw_path
    candidates = [
        raw_path,
        os.path.join(REPO_ROOT, raw_path),
        os.path.join(REPO_ROOT, "resources", "externals", "source_assets", "procedural_audio", raw_path),
        os.path.join(REPO_ROOT, "resources", "externals", "source_assets", "procedural_audio", "defs", raw_path),
        os.path.join(REPO_ROOT, "resources", "externals", "source_assets", "supercollider", raw_path),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(f"SuperCollider script not found: '{raw_path}'")


def _fit_audio(data: np.ndarray, frames: int, channels: int) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.shape[1] != channels:
        if channels == 1:
            arr = np.mean(arr, axis=1, keepdims=True)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, channels, axis=1)
        else:
            arr = arr[:, :channels]
    if arr.shape[0] > frames:
        arr = arr[:frames]
    elif arr.shape[0] < frames:
        arr = np.pad(arr, ((0, frames - arr.shape[0]), (0, 0)), mode="constant")
    return np.ascontiguousarray(arr, dtype=np.float32)


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render a SuperCollider SynthDef layer into a float32 (frames, channels) buffer."""
    _ = presets
    raw_scd = str(params.get("scd_path", "")).strip()
    if not raw_scd:
        raise ValueError("sc_nrt layer requires 'params.scd_path'")
    scd_path = resolve_scd_path(raw_scd)
    target_frames = max(1, int(round(duration_sec * sr)))
    target_ch = 2 if int(channels) >= 2 else 1

    if bool(params.get("legacy_nrt", False)):
        with tempfile.TemporaryDirectory(prefix="sc_nrt_legacy_") as td:
            out_wav = os.path.join(td, "layer.wav")
            legacy_params = dict(params.get("args") or {})
            legacy_params.setdefault("sample_rate", int(sr))
            legacy_params.setdefault("channels", target_ch)
            legacy_params.setdefault("duration_sec", float(duration_sec))
            legacy_params.setdefault("seed", int(seed))
            res = run_legacy_sclang_nrt(scd_path, out_wav, params=legacy_params, timeout=int(params.get("timeout", 120)))
            if not res["ok"]:
                raise RuntimeError(f"legacy sc_nrt failed for '{scd_path}': {res['errors']}")
            data, _ = read_audio(out_wav)
            return _fit_audio(data, target_frames, target_ch)

    if bool(params.get("lint", True)):
        with open(scd_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        lint_cat = str(params.get("lint_category", "sfx" if target_ch == 1 else "ambient"))
        lint_res = lint_sc_source(src, category=lint_cat)
        if not lint_res["ok"]:
            raise RuntimeError(f"SC static lint failed for '{scd_path}': {', '.join(lint_res['errors'])}")

    manifest = compile_sc_defs(scd_path, cache_dir=params.get("cache_dir"))
    defs = manifest.get("defs", {})
    if not defs:
        raise RuntimeError(f"No SynthDefs compiled from '{scd_path}'")

    synthdef_name = params.get("synthdef")
    if synthdef_name:
        if synthdef_name not in defs:
            raise KeyError(
                f"SynthDef '{synthdef_name}' not found in '{scd_path}'. Available: {', '.join(sorted(defs))}"
            )
        compiled_def = defs[synthdef_name]
    elif len(defs) == 1:
        compiled_def = next(iter(defs.values()))
    else:
        raise ValueError(
            f"Multiple SynthDefs in '{scd_path}'; specify 'params.synthdef' from: {', '.join(sorted(defs))}"
        )

    with tempfile.TemporaryDirectory(prefix="sc_nrt_layer_") as td:
        out_wav = os.path.join(td, "layer.wav")
        res = render_sc_synthdef(
            compiled_def,
            out_wav=out_wav,
            duration_sec=duration_sec,
            sr=sr,
            channels=target_ch,
            args=params.get("args"),
            events=params.get("events"),
            seed=int(seed),
            timeout=int(params.get("timeout", 60)),
        )
        if not res["ok"]:
            raise RuntimeError(f"scsynth -N failed for '{def_label(compiled_def)}': {res['error']}")
        data, _ = read_audio(out_wav)
        return _fit_audio(data, target_frames, target_ch)


def def_label(compiled_def: Dict[str, Any]) -> str:
    return str(compiled_def.get("name", "unknown"))
