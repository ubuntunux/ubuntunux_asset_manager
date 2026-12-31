"""Reference-guided differential evolution optimizer producing pure procedural vocal_tract .data recipes."""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import optimize

from .engines import render_recipe
from .extractor import extract_vocal_recipe
from .io_ogg import read_audio
from .mastering import compare_arrays

# Continuous search space: (dot_path, (lo, hi))
_SEARCH_PARAMS: List[Tuple[str, Tuple[float, float]]] = [
    ("layers.0.params.tract_length_cm", (11.0, 34.0)),
    ("layers.0.params.f0_scale", (0.65, 1.45)),
    ("layers.0.params.jitter_pct", (2.0, 18.0)),
    ("layers.0.params.shimmer_pct", (4.0, 26.0)),
    ("layers.0.params.subharmonic_amt", (0.05, 0.85)),
    ("layers.0.params.ventricular_depth", (0.05, 0.75)),
    ("layers.0.params.rasp_noise_amt", (0.05, 1.25)),
    ("layers.0.params.biphonation_amt", (0.0, 0.55)),
    ("layers.0.params.breathiness", (0.08, 0.75)),
    ("layers.0.params.frication_amt", (0.04, 0.55)),
    ("layers.0.params.wall_damping", (0.975, 0.996)),
    ("layers.0.params.chest_mix", (0.0, 0.95)),
    ("post.lpf_hz", (1200.0, 5200.0)),
    ("post.tilt_db", (-5.5, 2.0)),
]


def _set_path(data: Dict[str, Any], path: str, val: float) -> None:
    parts = path.split(".")
    cur: Any = data
    for p in parts[:-1]:
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    last = parts[-1]
    if isinstance(cur, list):
        cur[int(last)] = round(float(val), 4)
    else:
        cur[last] = round(float(val), 4)


def fit_vocal_recipe(
    ref_audio_path: str,
    out_data_path: str,
    presets_dir: str,
    base_recipe_path: str | None = None,
    maxiter: int = 20,
    popsize: int = 6,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit vocal_tract parameters to a reference recording using differential evolution (pure data output)."""
    ref_data, ref_sr = read_audio(ref_audio_path)
    ref_mono = np.mean(ref_data.astype(np.float64), axis=1) if ref_data.ndim == 2 else ref_data.astype(np.float64)

    # Cap optimization target duration to 2.0 s for speed & focus on core vocal timbre.
    max_samples = int(2.0 * ref_sr)
    if ref_mono.size > max_samples:
        # Pick highest-energy 2.0 s window.
        win_step = max(1, int(0.1 * ref_sr))
        best_s = 0
        best_e = -1.0
        for s in range(0, ref_mono.size - max_samples + 1, win_step):
            e = float(np.mean(ref_mono[s : s + max_samples] ** 2))
            if e > best_e:
                best_e = e
                best_s = s
        ref_trim = ref_mono[best_s : best_s + max_samples]
    else:
        ref_trim = ref_mono

    # Initialize contours + LPC tract keyframes from extractor (or caller's base recipe).
    if base_recipe_path and os.path.isfile(base_recipe_path):
        with open(base_recipe_path, "r", encoding="utf-8") as f:
            base_recipe = json.load(f)
    else:
        tmp_path = out_data_path + ".init.tmp"
        base_recipe = extract_vocal_recipe(ref_audio_path, tmp_path, num_keyframes=5)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    base_recipe["duration_sec"] = round(float(np.clip(ref_trim.size / ref_sr, 0.3, 2.0)), 3)
    base_recipe["sample_rate"] = 22050  # Fast eval rate during optimization
    base_recipe["audit_profile"] = "vocal_growl"
    base_recipe["space"] = {"preset": "outdoor_near"}
    base_recipe.setdefault("post", {})
    base_recipe["post"].setdefault("hpf_hz", 45.0)
    base_recipe["post"].setdefault("dc_block", True)

    # Downsample reference to 22050 Hz once for fast objective evaluation.
    if ref_sr != 22050:
        from scipy import signal as sp_sig
        ref_eval = sp_sig.resample_poly(ref_trim, 22050, ref_sr)
    else:
        ref_eval = ref_trim

    bounds = [b for _, b in _SEARCH_PARAMS]

    def _objective(vec: np.ndarray) -> float:
        cand_cfg = copy.deepcopy(base_recipe)
        for (path, _), val in zip(_SEARCH_PARAMS, vec):
            _set_path(cand_cfg, path, float(val))
        try:
            audio, sr_c, _ = render_recipe(cand_cfg, presets_dir, seed_override=seed)
            cand_mono = np.mean(audio.astype(np.float64), axis=1) if audio.ndim == 2 else audio.astype(np.float64)
            if not np.all(np.isfinite(cand_mono)):
                return 1e4
            m = compare_arrays(ref_eval, 22050, cand_mono, sr_c)
            loss = (
                1.6 * m["mel_l1_db"]
                + 0.35 * m["mean_band_diff_db"]
                + 8.0 * m["periodicity_diff"]
                + 4.0 * abs(math.log(max(m["centroid_ratio"], 1e-3)))
            )
            return float(loss)
        except Exception:
            return 1e4

    # Use conservative popsize/maxiter so fitting finishes well under 90 s on CPU.
    result = optimize.differential_evolution(
        _objective,
        bounds=bounds,
        maxiter=max(3, int(maxiter)),
        popsize=max(3, int(popsize)),
        tol=0.02,
        polish=False,
        seed=seed,
        workers=1,
    )

    fitted = copy.deepcopy(base_recipe)
    fitted["sample_rate"] = 44100
    fitted["name"] = os.path.splitext(os.path.basename(out_data_path))[0]
    fitted["description"] = f"Pure procedural vocal_tract recipe fitted to {os.path.basename(ref_audio_path)} (zero raw samples)"
    for (path, _), val in zip(_SEARCH_PARAMS, result.x):
        _set_path(fitted, path, float(val))

    os.makedirs(os.path.dirname(os.path.abspath(out_data_path)), exist_ok=True)
    with open(out_data_path, "w", encoding="utf-8") as f:
        json.dump(fitted, f, indent=2)

    # Compute final full-resolution 44.1 kHz comparison metrics.
    final_audio, final_sr, _ = render_recipe(fitted, presets_dir, seed_override=seed)
    final_mono = np.mean(final_audio.astype(np.float64), axis=1) if final_audio.ndim == 2 else final_audio.astype(np.float64)
    metrics = compare_arrays(ref_trim, ref_sr, final_mono, final_sr)
    return fitted, metrics
