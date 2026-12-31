"""Engine registry and multi-layer data-driven recipe renderer."""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Callable, Dict, List, Set

import numpy as np

from ..mastering import apply_post_fx, make_seamless_loop, master_audio
from ..space import apply_space
from . import fire, fluid, modal, noise_env, sc_nrt, vocal_tract

EngineFn = Callable[
    [Dict[str, Any], int, float, int, int, Dict[str, Any] | None],
    np.ndarray,
]

ENGINE_REGISTRY: Dict[str, EngineFn] = {
    "fluid": fluid.render,
    "modal": modal.render,
    "noise_env": noise_env.render,
    "vocal_tract": vocal_tract.render,
    "fire": fire.render,
    "sc_nrt": sc_nrt.render,
}


def migrate_recipe(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Non-destructively normalize v1 recipes to schema_version=2."""
    data = copy.deepcopy(recipe)
    version = int(data.get("schema_version", 1))
    if version < 2:
        data["schema_version"] = 2
    return data


def apply_macros(recipe: Dict[str, Any], macro_values: Dict[str, float] | None) -> Dict[str, Any]:
    """Expand normalized [0, 1] macro knobs into target dotted parameter overrides."""
    if not macro_values:
        return recipe
    macros_def = recipe.get("macros")
    if not isinstance(macros_def, dict):
        return recipe
    overrides: Dict[str, Any] = {}
    for macro_name, raw_val in macro_values.items():
        bindings = macros_def.get(macro_name)
        if not bindings:
            continue
        t = float(np.clip(float(raw_val), 0.0, 1.0))
        if isinstance(bindings, dict):
            bindings = [bindings]
        for bind in bindings:
            target = str(bind.get("target", "")).strip()
            if not target:
                continue
            lo = float(bind.get("min", 0.0))
            hi = float(bind.get("max", 1.0))
            curve = str(bind.get("curve", "linear"))
            if curve == "exp" and lo > 0.0 and hi > 0.0:
                val = lo * ((hi / lo) ** t)
            else:
                val = lo + (hi - lo) * t
            overrides[target] = round(val, 5)
    return apply_dot_overrides(recipe, overrides) if overrides else recipe


def load_presets(presets_dir: str) -> Dict[str, Any]:
    presets: Dict[str, Any] = {}
    if not os.path.isdir(presets_dir):
        return presets
    for fname in ("materials.data", "spaces.data"):
        fpath = os.path.join(presets_dir, fname)
        if os.path.isfile(fpath):
            key = os.path.splitext(fname)[0]
            with open(fpath, "r", encoding="utf-8") as f:
                presets[key] = json.load(f)
    return presets


def apply_dot_overrides(recipe: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of `recipe` with dotted-path overrides (e.g. layers.0.params.size_scale=1.2)."""
    data = copy.deepcopy(recipe)
    for path, val in overrides.items():
        parts = path.split(".")
        cur: Any = data
        for p in parts[:-1]:
            if isinstance(cur, list):
                cur = cur[int(p)]
            elif isinstance(cur, dict):
                if p not in cur:
                    cur[p] = {}
                cur = cur[p]
            else:
                raise KeyError(f"Cannot traverse '{p}' in override path '{path}'")
        last = parts[-1]
        if isinstance(cur, list):
            cur[int(last)] = val
        elif isinstance(cur, dict):
            cur[last] = val
        else:
            raise KeyError(f"Cannot set '{last}' in override path '{path}'")
    return data


def _pan_mix(layer_audio: np.ndarray, gain_db: float, pan: float, target_ch: int) -> np.ndarray:
    gain = 10.0 ** (gain_db / 20.0)
    arr = layer_audio.astype(np.float64) * gain
    if target_ch == 1:
        if arr.shape[1] == 1:
            return arr
        return (0.5 * (arr[:, 0] + arr[:, 1]))[:, np.newaxis]

    # Stereo mix with equal-power pan law.
    ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * 0.25 * math.pi
    gl = math.cos(ang) * math.sqrt(2.0)
    gr = math.sin(ang) * math.sqrt(2.0)
    if arr.shape[1] == 1:
        out = np.empty((arr.shape[0], 2), dtype=np.float64)
        out[:, 0] = arr[:, 0] * gl
        out[:, 1] = arr[:, 0] * gr
        return out
    # Mild stereo pan balance for stereo source layers.
    out = np.empty((arr.shape[0], 2), dtype=np.float64)
    out[:, 0] = arr[:, 0] * min(1.0, gl)
    out[:, 1] = arr[:, 1] * min(1.0, gr)
    return out


def render_recipe_with_stems(
    recipe: Dict[str, Any],
    presets_dir: str,
    overrides: Dict[str, Any] | None = None,
    macros: Dict[str, float] | None = None,
    solo: Set[str] | None = None,
    mute: Set[str] | None = None,
    seed_override: int | None = None,
    sample_rate_override: int | None = None,
) -> tuple[np.ndarray, int, Dict[str, Any], Dict[str, np.ndarray]]:
    """Render a full `.data` recipe and return `(mastered, sr, meta, raw_layer_stems)`."""
    cfg = migrate_recipe(recipe)
    cfg = apply_macros(cfg, macros)
    if overrides:
        cfg = apply_dot_overrides(cfg, overrides)
    presets = load_presets(presets_dir)

    sr = int(sample_rate_override if sample_rate_override is not None else cfg.get("sample_rate", 44100))
    channels = 2 if int(cfg.get("channels", 1)) >= 2 else 1
    duration_sec = max(0.05, float(cfg.get("duration_sec", 1.0)))
    is_loop = bool(cfg.get("loop", False))
    loop_cfg = cfg.get("loop_config", {}) if isinstance(cfg.get("loop_config"), dict) else {}
    warmup_sec = max(0.0, float(loop_cfg.get("warmup_sec", 1.0))) if is_loop else 0.0
    xfade_sec = max(0.0, float(loop_cfg.get("xfade_sec", min(2.0, duration_sec * 0.25)))) if is_loop else 0.0

    render_dur = duration_sec + warmup_sec + xfade_sec
    render_frames = max(1, int(round(render_dur * sr)))
    mix = np.zeros((render_frames, channels), dtype=np.float64)
    stems: Dict[str, np.ndarray] = {}

    base_seed = int(seed_override if seed_override is not None else cfg.get("seed", 1337))
    layers: List[Dict[str, Any]] = cfg.get("layers", [])
    if not layers:
        raise ValueError("Recipe has no 'layers'")

    active_count = 0
    for idx, layer in enumerate(layers):
        name = str(layer.get("name", f"layer_{idx}"))
        enabled = bool(layer.get("enabled", True))
        if solo:
            if name not in solo:
                continue
        else:
            if not enabled:
                continue
            if mute and name in mute:
                continue

        engine_name = str(layer.get("engine", ""))
        if engine_name not in ENGINE_REGISTRY:
            raise ValueError(f"Layer '{name}' uses unknown engine '{engine_name}'")

        layer_seed = base_seed + int(layer.get("seed_offset", idx * 1009))
        layer_params = layer.get("params", {}) or {}
        gain_db = float(layer.get("gain_db", 0.0))
        delay_ms = max(0.0, float(layer.get("delay_ms", 0.0)))
        pan = float(layer.get("pan", 0.0))

        raw_layer = ENGINE_REGISTRY[engine_name](
            layer_params, sr, render_dur, channels, layer_seed, presets
        )
        mixed_layer = _pan_mix(raw_layer, gain_db, pan, channels)

        layer_buf = np.zeros((render_frames, channels), dtype=np.float64)
        delay_samples = int(round(delay_ms * 1e-3 * sr))
        if delay_samples < render_frames:
            avail = min(mixed_layer.shape[0], render_frames - delay_samples)
            layer_buf[delay_samples : delay_samples + avail] = mixed_layer[:avail]
            mix += layer_buf
        stems[name] = layer_buf.astype(np.float32)
        active_count += 1

    if active_count == 0:
        raise ValueError("No active layers left after applying enabled/solo/mute filters")

    # Apply optional texture skinning (Micro-IR / RAVE / air enhancer) before space.
    texture_cfg = cfg.get("texture")
    if texture_cfg:
        from ..textures import apply_texture_chain

        textured = apply_texture_chain(mix, sr, texture_cfg)
    else:
        textured = mix

    # Apply physical acoustic space (air absorption, early reflections, 8-ch FDN).
    spatial = apply_space(textured, sr, cfg.get("space"), presets_dir, channels)

    # Apply post-FX (DC block, filters, pedalboard, saturation) BEFORE loop wrap.
    audio = apply_post_fx(spatial, sr, cfg.get("post"), is_loop=is_loop)

    # Slice & crossfade seamless loop after reverb + filtering so tails wrap naturally.
    if is_loop:
        audio = make_seamless_loop(audio, sr, warmup_sec, duration_sec, xfade_sec)

    # Final ITU-R BS.1770-4 LUFS normalization + true-peak ceiling limiting.
    target_lufs = float(cfg.get("target_lufs", -16.0))
    peak_limit_db = float(cfg.get("peak_limit_db", -1.5))
    audio = master_audio(audio, sr, target_lufs=target_lufs, peak_limit_db=peak_limit_db)

    meta = {
        "schema_version": int(cfg.get("schema_version", 2)),
        "name": cfg.get("name", "unnamed"),
        "sr": sr,
        "channels": channels,
        "loop": is_loop,
        "target_lufs": target_lufs,
        "ogg_quality": float(cfg.get("ogg_quality", 0.8)),
        "seed": base_seed,
        "audit_profile": cfg.get("audit_profile"),
    }
    return audio, sr, meta, stems


def render_recipe(
    recipe: Dict[str, Any],
    presets_dir: str,
    overrides: Dict[str, Any] | None = None,
    solo: Set[str] | None = None,
    mute: Set[str] | None = None,
    seed_override: int | None = None,
    macros: Dict[str, float] | None = None,
    sample_rate_override: int | None = None,
) -> tuple[np.ndarray, int, Dict[str, Any]]:
    """Render a full `.data` recipe through layers -> texture -> space -> loop -> post-FX -> LUFS."""
    audio, sr, meta, _ = render_recipe_with_stems(
        recipe,
        presets_dir,
        overrides=overrides,
        macros=macros,
        solo=solo,
        mute=mute,
        seed_override=seed_override,
        sample_rate_override=sample_rate_override,
    )
    return audio, sr, meta
