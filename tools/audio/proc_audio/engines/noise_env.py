"""Pure parametric multi-band envelope-shaped noise engine (zero raw audio samples)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy import signal


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render sum of bandpass-filtered white noise bands shaped by time-amplitude envelopes."""
    del presets
    rng = np.random.default_rng(seed)
    frames = max(1, int(round(duration_sec * sr)))
    mono = np.zeros(frames, dtype=np.float64)

    bands: List[List[Any]] = params.get("bands", [])
    if not bands:
        return np.zeros((frames, channels), dtype=np.float32)

    t_ms = (np.arange(frames, dtype=np.float64) / sr) * 1000.0
    nyq = 0.5 * sr

    for entry in bands:
        if len(entry) < 3:
            continue
        lo_hz = max(25.0, min(float(entry[0]), sr * 0.43))
        hi_hz = max(lo_hz + 15.0, min(float(entry[1]), sr * 0.45))
        env_pts = entry[2]
        if not env_pts:
            continue

        pts = sorted(env_pts, key=lambda p: float(p[0]))
        xs = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
        ys = np.asarray([max(0.0, float(p[1])) for p in pts], dtype=np.float64)
        if float(np.max(ys)) <= 1e-6:
            continue

        env = np.interp(t_ms, xs, ys, left=0.0, right=0.0)
        noise = rng.standard_normal(frames)
        sos = signal.butter(2, [lo_hz / nyq, hi_hz / nyq], btype="bandpass", output="sos")
        band_sig = signal.sosfilt(sos, noise)
        # Normalize to unit RMS so envelope amplitudes correspond directly to band RMS.
        rms = float(np.sqrt(np.mean(band_sig * band_sig))) + 1e-12
        mono += (band_sig / rms) * env

    if channels == 2:
        out = np.empty((frames, 2), dtype=np.float32)
        out[:, 0] = mono.astype(np.float32)
        out[:, 1] = mono.astype(np.float32)
        return out
    return mono[:, np.newaxis].astype(np.float32)
