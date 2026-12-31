"""Physical acoustic space processor: air absorption, early reflections, and 8-ch Householder FDN."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict

import numpy as np
from numba import njit
from scipy import signal


@njit(cache=True)
def _fdn8_process(
    inp: np.ndarray,
    delays: np.ndarray,
    gains: np.ndarray,
    damp_a: float,
    early_delays: np.ndarray,
    early_gains_l: np.ndarray,
    early_gains_r: np.ndarray,
    early_damp: float,
    early_mix: float,
    late_mix: float,
    dry_mix: float,
) -> np.ndarray:
    """8-channel Householder FDN late reverberator + tapped early reflections."""
    frames = inp.shape[0]
    out = np.zeros((frames, 2), dtype=np.float64)

    max_delay = 1
    for i in range(8):
        if delays[i] > max_delay:
            max_delay = delays[i]
    max_early = 1
    num_early = early_delays.shape[0]
    for i in range(num_early):
        if early_delays[i] > max_early:
            max_early = early_delays[i]

    ring = np.zeros((8, max_delay + 2), dtype=np.float64)
    idx = np.zeros(8, dtype=np.int64)
    lp_state = np.zeros(8, dtype=np.float64)
    fb = np.zeros(8, dtype=np.float64)

    e_buf_l = np.zeros(max_early + 2, dtype=np.float64)
    e_buf_r = np.zeros(max_early + 2, dtype=np.float64)
    e_idx = 0
    e_lp_l = 0.0
    e_lp_r = 0.0

    in_scale = 1.0 / math.sqrt(8.0)

    for n in range(frames):
        xl = inp[n, 0]
        xr = inp[n, 1]
        xm = 0.5 * (xl + xr)

        # Early reflections ring buffer.
        e_buf_l[e_idx] = xl
        e_buf_r[e_idx] = xr
        el = 0.0
        er = 0.0
        for t in range(num_early):
            d = early_delays[t]
            r_idx = e_idx - d
            if r_idx < 0:
                r_idx += max_early + 2
            src = 0.5 * (e_buf_l[r_idx] + e_buf_r[r_idx])
            el += src * early_gains_l[t]
            er += src * early_gains_r[t]
        e_lp_l = (1.0 - early_damp) * el + early_damp * e_lp_l
        e_lp_r = (1.0 - early_damp) * er + early_damp * e_lp_r
        e_idx += 1
        if e_idx >= max_early + 2:
            e_idx = 0

        # Read 8 FDN delay lines and apply per-line 1-pole LPF damping.
        sum_fb = 0.0
        for i in range(8):
            d = delays[i]
            buf_len = max_delay + 2
            r_idx = idx[i] - d
            if r_idx < 0:
                r_idx += buf_len
            v = ring[i, r_idx]
            lp_state[i] = (1.0 - damp_a) * v + damp_a * lp_state[i]
            fb[i] = lp_state[i] * gains[i]
            sum_fb += fb[i]

        # Householder orthogonal feedback matrix: H = I - (2/N) 11^T.
        h_term = 0.25 * sum_fb
        late_l = 0.0
        late_r = 0.0
        for i in range(8):
            feed = xl if (i & 1) == 0 else xr
            inj = 0.5 * feed + 0.5 * xm
            val = (fb[i] - h_term) + inj * in_scale
            # Gentle numerical safety clamp against extreme feedback.
            if val > 4.0:
                val = 4.0
            elif val < -4.0:
                val = -4.0
            ring[i, idx[i]] = val
            idx[i] += 1
            if idx[i] >= max_delay + 2:
                idx[i] = 0
            if (i & 1) == 0:
                late_l += fb[i]
            else:
                late_r += fb[i]

        late_l *= 0.5
        late_r *= 0.5

        out[n, 0] = xl * dry_mix + e_lp_l * early_mix + late_l * late_mix
        out[n, 1] = xr * dry_mix + e_lp_r * early_mix + late_r * late_mix

    return out


def load_space_presets(presets_dir: str) -> Dict[str, Dict[str, Any]]:
    path = os.path.join(presets_dir, "spaces.data")
    if not os.path.isfile(path):
        return {
            "close_dry": {
                "enabled": False,
                "distance_m": 0.0,
                "air_lpf_hz": 18000.0,
                "early_mix": 0.0,
                "late_mix": 0.0,
                "dry_mix": 1.0,
                "rt60_sec": 0.0,
                "damping_hz": 4000.0,
            }
        }
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def _air_absorption(audio: np.ndarray, sr: int, distance_m: float, base_lpf_hz: float) -> np.ndarray:
    """Gentle 1-pole distance air-absorption rolloff."""
    if distance_m <= 0.1 and base_lpf_hz >= sr * 0.45:
        return audio
    cutoff = min(base_lpf_hz, max(1200.0, 18500.0 * math.exp(-0.045 * max(0.0, distance_m))))
    cutoff = min(cutoff, sr * 0.46)
    sos = signal.butter(1, cutoff / (0.5 * sr), btype="lowpass", output="sos")
    return signal.sosfilt(sos, audio, axis=0)


def apply_space(
    audio: np.ndarray,
    sr: int,
    space_cfg: Dict[str, Any] | str | None,
    presets_dir: str,
    out_channels: int,
) -> np.ndarray:
    """Apply physical space acoustics (air absorption + early reflections + 8-ch FDN)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]

    if space_cfg is None:
        return x[:, :out_channels].astype(np.float32) if x.shape[1] >= out_channels else np.repeat(x, out_channels, axis=1).astype(np.float32)

    presets = load_space_presets(presets_dir)
    if isinstance(space_cfg, str):
        cfg = dict(presets.get(space_cfg, presets.get("close_dry", {})))
    else:
        preset_name = space_cfg.get("preset", "close_dry")
        cfg = dict(presets.get(preset_name, {}))
        cfg.update({k: v for k, v in space_cfg.items() if k != "preset"})

    distance_m = float(cfg.get("distance_m", 0.0))
    air_lpf_hz = float(cfg.get("air_lpf_hz", 18000.0))

    # Promote to stereo for spatial processing when needed.
    if x.shape[1] == 1:
        stereo = np.repeat(x, 2, axis=1)
    else:
        stereo = x[:, :2].copy()

    if not cfg.get("enabled", True):
        stereo = _air_absorption(stereo, sr, distance_m, air_lpf_hz)
        if out_channels == 1:
            return (0.5 * (stereo[:, 0] + stereo[:, 1]))[:, np.newaxis].astype(np.float32)
        return stereo.astype(np.float32)

    early_mix = float(cfg.get("early_mix", 0.08))
    late_mix = float(cfg.get("late_mix", 0.10))
    dry_mix = float(cfg.get("dry_mix", 1.0))
    rt60_sec = max(0.05, float(cfg.get("rt60_sec", 0.6)))
    damping_hz = float(cfg.get("damping_hz", 3500.0))
    early_damp_hz = float(cfg.get("early_damp_hz", 4200.0))

    # Apply distance air absorption to the input before reflections.
    stereo_air = _air_absorption(stereo, sr, distance_m, air_lpf_hz)

    # Mutually prime FDN delay lengths (ms), optionally scaled by room_scale.
    room_scale = max(0.35, float(cfg.get("room_scale", 1.0)))
    base_delays_ms = cfg.get(
        "fdn_delays_ms",
        [19.3, 23.7, 29.1, 34.9, 41.3, 47.9, 55.7, 63.1],
    )
    delays = np.array(
        [max(16, int(round(d * room_scale * 1e-3 * sr))) for d in base_delays_ms[:8]],
        dtype=np.int64,
    )
    gains = np.array(
        [10.0 ** (-3.0 * (float(d) / sr) / rt60_sec) for d in delays],
        dtype=np.float64,
    )
    gains = np.clip(gains, 0.0, 0.992)

    damp_a = math.exp(-2.0 * math.pi * min(damping_hz, sr * 0.42) / sr)
    early_damp = math.exp(-2.0 * math.pi * min(early_damp_hz, sr * 0.42) / sr)

    taps = cfg.get(
        "early_taps",
        [
            [6.2, -0.45, 0.42],
            [11.7, 0.55, 0.34],
            [17.3, -0.70, 0.27],
            [23.9, 0.30, 0.22],
            [31.4, 0.78, 0.18],
            [42.1, -0.35, 0.14],
        ],
    )
    early_delays = np.array([max(4, int(round(t[0] * room_scale * 1e-3 * sr))) for t in taps], dtype=np.int64)
    early_gains_l = np.zeros(len(taps), dtype=np.float64)
    early_gains_r = np.zeros(len(taps), dtype=np.float64)
    for i, t in enumerate(taps):
        pan = float(np.clip(t[1], -1.0, 1.0))
        gain = float(t[2])
        ang = (pan + 1.0) * 0.25 * math.pi
        early_gains_l[i] = gain * math.cos(ang)
        early_gains_r[i] = gain * math.sin(ang)

    wet = _fdn8_process(
        stereo_air,
        delays,
        gains,
        damp_a,
        early_delays,
        early_gains_l,
        early_gains_r,
        early_damp,
        early_mix,
        late_mix,
        dry_mix,
    )

    if out_channels == 1:
        return (0.5 * (wet[:, 0] + wet[:, 1]))[:, np.newaxis].astype(np.float32)
    return wet.astype(np.float32)
