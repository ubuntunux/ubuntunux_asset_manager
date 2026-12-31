"""Van den Doel (2005) Minnaert physical bubble simulator for rivers, streams, rain, and shore."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from numba import njit
from scipy import signal


@njit(cache=True)
def _render_bubbles(
    out: np.ndarray,
    sr: int,
    start_samples: np.ndarray,
    radii_m: np.ndarray,
    pans: np.ndarray,
    amps: np.ndarray,
    xi: float,
    lpf_cutoff_hz: float,
) -> None:
    """Synthesize Minnaert oscillating air bubbles with upward pitch glide and stereo pan."""
    frames = out.shape[0]
    n_bubbles = start_samples.shape[0]
    nyq_limit = 0.42 * sr
    two_pi = 2.0 * math.pi
    dt = 1.0 / sr

    for b in range(n_bubbles):
        t0 = start_samples[b]
        if t0 < 0 or t0 >= frames:
            continue

        r = radii_m[b]
        if r < 1e-4:
            r = 1e-4
        f0 = 3.0 / r
        if f0 > nyq_limit or f0 < 55.0:
            continue

        # Van den Doel (2005) physical Minnaert damping rate (s^-1).
        d = 0.13 / r + 0.0072 * (r ** -1.5)
        if d < 18.0:
            d = 18.0
        if d > 3500.0:
            d = 3500.0

        # Distance/air rolloff reduces high tiny bubbles smoothly.
        freq_atten = 1.0 / (1.0 + (f0 / lpf_cutoff_hz) ** 2)
        amp = amps[b] * freq_atten
        if amp < 1e-5:
            continue

        dur_s = min(0.18, 6.9 / d)
        length = int(dur_s * sr)
        if length < 8:
            length = 8
        end = t0 + length
        if end > frames:
            end = frames

        # Equal-power stereo pan.
        pan = pans[b]
        ang = (pan + 1.0) * 0.25 * math.pi
        gl = math.cos(ang) * amp
        gr = math.sin(ang) * amp

        phase = 0.0
        # Short cosine attack (~0.25 ms) avoids clicky onset on large bubbles.
        att_len = max(4, int(0.00025 * sr))
        env = 1.0
        env_mul = math.exp(-d * dt)

        for k in range(end - t0):
            t = k * dt
            # Upward pitch glide as bubble rises near surface.
            inst_f = f0 * (1.0 + xi * d * t)
            if inst_f > nyq_limit:
                inst_f = nyq_limit
            phase += two_pi * inst_f * dt
            a = env
            if k < att_len:
                a *= 0.5 * (1.0 - math.cos(math.pi * (k / att_len)))
            s = math.sin(phase) * a
            out[t0 + k, 0] += s * gl
            out[t0 + k, 1] += s * gr
            env *= env_mul


def _generate_flow_bed(
    frames: int,
    sr: int,
    rng: np.random.Generator,
    cutoff_lo: float,
    cutoff_hi: float,
    mod_hz: float,
    mod_depth: float,
) -> np.ndarray:
    """Stereo-decorrelated non-resonant turbulent water flow bed."""
    white = rng.standard_normal((frames, 2))
    # Smooth pink/brown hybrid tilt via cascaded lowpass & highpass.
    sos_hi = signal.butter(2, max(25.0, cutoff_lo) / (0.5 * sr), btype="highpass", output="sos")
    sos_lo = signal.butter(2, min(cutoff_hi, sr * 0.44) / (0.5 * sr), btype="lowpass", output="sos")
    bed = signal.sosfilt(sos_hi, white, axis=0)
    bed = signal.sosfilt(sos_lo, bed, axis=0)

    # Second gentler body shelf for warm stream rumble.
    sos_low_body = signal.butter(2, min(280.0, sr * 0.3) / (0.5 * sr), btype="lowpass", output="sos")
    body = signal.sosfilt(sos_low_body, white, axis=0)
    bed = bed * 0.55 + body * 0.90

    # Normalize RMS roughly to 1.0 before caller scales by flow_bed_gain.
    rms = float(np.sqrt(np.mean(bed * bed))) + 1e-9
    bed /= rms

    # Smooth multi-octave current modulation.
    t = np.arange(frames, dtype=np.float64) / sr
    env_l = np.ones(frames, dtype=np.float64)
    env_r = np.ones(frames, dtype=np.float64)
    for k, ratio in enumerate((0.43, 1.0, 2.17)):
        w = 2.0 * math.pi * mod_hz * ratio
        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        wt = (0.5 ** k) * mod_depth * 0.55
        env_l += wt * np.sin(w * t + p1)
        env_r += wt * np.sin(w * t + p2)
    env_l = np.clip(env_l, 0.25, 1.85)
    env_r = np.clip(env_r, 0.25, 1.85)
    bed[:, 0] *= env_l
    bed[:, 1] *= env_r
    return bed


def _sample_power_law_radii(
    rng: np.random.Generator,
    count: int,
    r_min_m: float,
    r_max_m: float,
    alpha: float,
) -> np.ndarray:
    u = rng.random(count)
    if abs(alpha - 1.0) < 1e-3:
        return r_min_m * ((r_max_m / r_min_m) ** u)
    p = 1.0 - alpha
    lo = r_min_m ** p
    hi = r_max_m ** p
    return (lo + u * (hi - lo)) ** (1.0 / p)


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render Minnaert physical fluid/stream audio."""
    del presets
    rng = np.random.default_rng(seed)
    frames = max(1, int(round(duration_sec * sr)))
    out = np.zeros((frames, 2), dtype=np.float64)

    bubble_rate_hz = max(0.0, float(params.get("bubble_rate_hz", 1200.0)))
    r_min_m = max(0.2, float(params.get("r_min_mm", 0.6))) * 1e-3
    r_max_m = max(r_min_m * 1.1, float(params.get("r_max_mm", 9.0))) * 1e-3
    power_alpha = max(1.1, float(params.get("power_alpha", 2.55)))
    xi = float(params.get("pitch_glide_xi", 0.13))
    flow_mod_hz = max(0.05, float(params.get("flow_mod_hz", 0.35)))
    flow_mod_depth = float(np.clip(params.get("flow_mod_depth", 0.45), 0.0, 1.0))
    lpf_cutoff_hz = max(800.0, float(params.get("bubble_lpf_hz", 6500.0)))
    stereo_width = float(np.clip(params.get("stereo_width", 0.85), 0.0, 1.0))
    flow_bed_gain = float(params.get("flow_bed_gain", 0.18))
    flow_bed_lo_hz = float(params.get("flow_bed_lo_hz", 90.0))
    flow_bed_hi_hz = float(params.get("flow_bed_hi_hz", 2400.0))
    splash_rate_hz = max(0.0, float(params.get("splash_rate_hz", 2.2)))
    splash_gain = float(params.get("splash_gain", 0.7))

    # Build smooth current-density modulation envelope for spawning bubbles.
    env_len = max(64, int(round(duration_sec * 50.0)))
    t_env = np.linspace(0.0, duration_sec, env_len, endpoint=False)
    mod_env = np.ones(env_len, dtype=np.float64)
    for k, ratio in enumerate((0.5, 1.0, 2.3)):
        ph = rng.uniform(0.0, 2.0 * math.pi)
        mod_env += (0.55 ** k) * flow_mod_depth * 0.6 * np.sin(2.0 * math.pi * flow_mod_hz * ratio * t_env + ph)
    mod_env = np.clip(mod_env, 0.25, 2.0)
    mod_probs = mod_env / np.sum(mod_env)

    # Primary continuous bubble stream.
    n_bubbles = int(rng.poisson(max(0.0, bubble_rate_hz * duration_sec)))
    start_list = []
    radii_list = []
    pan_list = []
    amp_list = []

    if n_bubbles > 0:
        bins = rng.choice(env_len, size=n_bubbles, p=mod_probs)
        jitter = rng.random(n_bubbles)
        starts = np.floor((bins + jitter) / env_len * frames).astype(np.int64)
        radii = _sample_power_law_radii(rng, n_bubbles, r_min_m, r_max_m, power_alpha)
        pans = rng.uniform(-stereo_width, stereo_width, size=n_bubbles)
        # Larger bubbles radiate proportionally more low-mid energy.
        size_weight = np.clip((radii / 0.0025) ** 1.15, 0.20, 2.8)
        amps = size_weight * rng.uniform(0.25, 1.0, size=n_bubbles) * 0.11
        start_list.append(starts)
        radii_list.append(radii)
        pan_list.append(pans)
        amp_list.append(amps)

    # Intermittent surface splash micro-clusters (bursts of 6-14 rapid bubbles).
    if splash_rate_hz > 0.0:
        n_splashes = int(rng.poisson(splash_rate_hz * duration_sec))
        for _ in range(n_splashes):
            c_start = int(rng.integers(0, max(1, frames - 1)))
            c_pan = float(rng.uniform(-stereo_width * 0.9, stereo_width * 0.9))
            c_size = int(rng.integers(6, 15))
            c_spread = int(rng.uniform(0.035, 0.11) * sr)
            c_starts = c_start + rng.integers(0, max(2, c_spread), size=c_size)
            c_radii = _sample_power_law_radii(rng, c_size, r_min_m * 0.85, r_max_m * 1.15, power_alpha - 0.25)
            c_pans = np.clip(c_pan + rng.uniform(-0.18, 0.18, size=c_size), -1.0, 1.0)
            c_amps = np.clip((c_radii / 0.0025) ** 1.2, 0.25, 3.0) * rng.uniform(0.45, 1.0, size=c_size) * 0.16 * splash_gain
            start_list.append(c_starts.astype(np.int64))
            radii_list.append(c_radii)
            pan_list.append(c_pans)
            amp_list.append(c_amps)

    if start_list:
        _render_bubbles(
            out,
            sr,
            np.concatenate(start_list),
            np.concatenate(radii_list),
            np.concatenate(pan_list),
            np.concatenate(amp_list),
            xi,
            lpf_cutoff_hz,
        )

    # Optional soft non-resonant turbulent water bed for fullness.
    if flow_bed_gain > 1e-4:
        bed = _generate_flow_bed(
            frames,
            sr,
            rng,
            flow_bed_lo_hz,
            flow_bed_hi_hz,
            flow_mod_hz,
            flow_mod_depth,
        )
        out += bed * flow_bed_gain

    if channels == 1:
        return (0.5 * (out[:, 0] + out[:, 1]))[:, np.newaxis].astype(np.float32)
    return out.astype(np.float32)
