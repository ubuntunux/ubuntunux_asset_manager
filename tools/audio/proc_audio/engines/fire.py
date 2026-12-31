"""Non-fluttering thermal draft + Hawkes clustered crackles + resin sizzles + wood modal pops."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
from numba import njit
from scipy import signal


@njit(cache=True)
def _sample_hawkes_events(
    duration_sec: float,
    base_rate: float,
    branching: float,
    decay_hz: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ogata thinning algorithm for self-exciting Hawkes process crackle cascades."""
    np.random.seed(seed & 0x7FFFFFFF)
    max_events = int(max(64.0, duration_sec * base_rate / max(0.15, 1.0 - branching) * 4.0 + 128.0))
    if max_events > 25000:
        max_events = 25000
    times = np.empty(max_events, dtype=np.float64)
    is_child = np.empty(max_events, dtype=np.float64)

    count = 0
    t = 0.0
    excitation = 0.0
    alpha = branching * decay_hz

    while t < duration_sec and count < max_events:
        lam_max = base_rate + excitation
        if lam_max < 0.05:
            lam_max = 0.05
        u1 = np.random.random()
        if u1 < 1e-12:
            u1 = 1e-12
        dt = -math.log(u1) / lam_max
        t += dt
        if t >= duration_sec:
            break
        excitation *= math.exp(-decay_hz * dt)
        lam_t = base_rate + excitation
        u2 = np.random.random()
        if u2 * lam_max <= lam_t:
            times[count] = t
            prob_child = excitation / max(lam_t, 1e-9)
            is_child[count] = 1.0 if (np.random.random() < prob_child) else 0.0
            count += 1
            excitation += alpha

    return times[:count], is_child[:count]


@njit(cache=True)
def _render_wood_pops(
    out: np.ndarray,
    sr: int,
    event_samples: np.ndarray,
    powers: np.ndarray,
    pitch_scales: np.ndarray,
    pans: np.ndarray,
    base_modes: np.ndarray,
    shock_noise: np.ndarray,
) -> None:
    """Render each crackle/resin-pop as Friedlander shockwave + 8-mode dry wood resonator burst."""
    frames = out.shape[0]
    n_events = event_samples.shape[0]
    n_modes = base_modes.shape[0]
    two_pi_over_sr = 2.0 * math.pi / sr
    nyq = 0.44 * sr
    dt = 1.0 / sr

    for e in range(n_events):
        t0 = event_samples[e]
        if t0 < 0 or t0 >= frames:
            continue
        pwr = powers[e]
        ps = pitch_scales[e]
        pan = pans[e]
        ang = (pan + 1.0) * 0.25 * math.pi
        gl = math.cos(ang) * pwr
        gr = math.sin(ang) * pwr

        burst_len = min(int(0.050 * sr), frames - t0)
        if burst_len < 12:
            continue

        # 1) Sub-ms Friedlander shockwave + crisp dry fracture crack.
        for k in range(burst_len):
            t_ms = k * dt * 1000.0
            shock = 0.0
            if t_ms < 1.8:
                x = t_ms / 0.16
                shock = x * math.exp(1.0 - x) * 0.95
                if t_ms > 0.14:
                    shock -= 0.40 * math.exp(-(t_ms - 0.14) / 0.35)
            snap_env = math.exp(-t_ms / (0.9 + 2.0 * min(1.2, pwr)))
            snap = shock_noise[(t0 + k) % frames] * snap_env * 0.85
            val = shock * 0.65 + snap
            out[t0 + k, 0] += val * gl
            out[t0 + k, 1] += val * gr

        # 2) 8-mode damped dry-timber cavity resonance.
        for m in range(n_modes):
            f = base_modes[m, 0] * ps
            if f < 100.0 or f >= nyq:
                continue
            decay_ms = base_modes[m, 1] / (0.65 + 0.35 * ps)
            if decay_ms < 1.0:
                decay_ms = 1.0
            amp = base_modes[m, 2] * (0.45 + 0.55 * min(1.4, pwr))
            r = math.exp(-6.907755 / (decay_ms * 1e-3 * sr))
            w = f * two_pi_over_sr
            rot_r = r * math.cos(w)
            rot_i = r * math.sin(w)
            zr = 0.0
            zi = amp * 0.45
            for k in range(burst_len):
                out[t0 + k, 0] += zi * gl
                out[t0 + k, 1] += zi * gr
                nr = zr * rot_r - zi * rot_i
                ni = zr * rot_i + zi * rot_r
                zr = nr
                zi = ni


@njit(cache=True)
def _render_cinders(
    out: np.ndarray,
    sr: int,
    cinder_samples: np.ndarray,
    cinder_amps: np.ndarray,
    cinder_pans: np.ndarray,
    cinder_freqs: np.ndarray,
) -> None:
    """Delicate high glowing-charcoal micro-ticks."""
    frames = out.shape[0]
    n = cinder_samples.shape[0]
    two_pi_over_sr = 2.0 * math.pi / sr
    for i in range(n):
        t0 = cinder_samples[i]
        if t0 < 0 or t0 >= frames:
            continue
        length = min(int(0.003 * sr), frames - t0)
        amp = cinder_amps[i]
        ang = (cinder_pans[i] + 1.0) * 0.25 * math.pi
        gl = math.cos(ang) * amp
        gr = math.sin(ang) * amp
        w = cinder_freqs[i] * two_pi_over_sr
        decay = math.exp(-2200.0 / sr)
        env = 1.0
        for k in range(length):
            s = math.sin(w * k) * env
            out[t0 + k, 0] += s * gl
            out[t0 + k, 1] += s * gr
            env *= decay


def _render_sizzles(
    out: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    sizzle_rate_hz: float,
    sizzle_gain: float,
    stereo_width: float,
) -> None:
    """Intermittent localized sap/resin sizzle bursts (0.25-1.2 s) in 2200-7800 Hz."""
    frames = out.shape[0]
    duration_sec = frames / sr
    if sizzle_rate_hz <= 0.0 or sizzle_gain <= 1e-4:
        return
    n_sizzles = int(rng.poisson(sizzle_rate_hz * duration_sec))
    if n_sizzles <= 0:
        return

    lo = min(2200.0, sr * 0.30)
    hi = min(7800.0, sr * 0.44)
    sos_sz = signal.butter(2, [lo / (0.5 * sr), hi / (0.5 * sr)], btype="bandpass", output="sos")

    for _ in range(n_sizzles):
        dur_s = float(rng.uniform(0.25, 1.2))
        length = min(frames, max(64, int(round(dur_s * sr))))
        t0 = int(rng.integers(0, max(1, frames - 1)))
        end = min(frames, t0 + length)
        actual_len = end - t0
        if actual_len < 32:
            continue

        noise = rng.standard_normal(actual_len)
        filtered = signal.sosfilt(sos_sz, noise)
        filtered /= float(np.std(filtered)) + 1e-9

        # Subtle grain modulation so sap sounds fizzy rather than steady hiss.
        grain = 0.55 + 0.45 * np.abs(rng.standard_normal(actual_len))
        grain = signal.lfilter([0.05], [1.0, -0.95], grain)
        grain /= float(np.mean(grain)) + 1e-9

        # Smooth cosine bell envelope (slow hiss onset and fade).
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, 2.0 * math.pi, actual_len, endpoint=False)))
        env = env ** 0.75

        amp = float(rng.uniform(0.4, 1.0)) * sizzle_gain
        pan = float(rng.uniform(-stereo_width * 0.85, stereo_width * 0.85))
        ang = (pan + 1.0) * 0.25 * math.pi
        sig = filtered * grain * env * amp
        out[t0:end, 0] += sig * math.cos(ang)
        out[t0:end, 1] += sig * math.sin(ang)


def _build_convection_bed(
    frames: int,
    sr: int,
    rng: np.random.Generator,
    convection_gain: float,
    draft_rate_hz: float,
    flame_breath_gain: float,
) -> np.ndarray:
    """Subtle non-fluttering warm thermal draft (ultra-slow modulation, no 3-16 Hz buffeting)."""
    out = np.zeros((frames, 2), dtype=np.float64)
    white = rng.standard_normal((frames, 2))

    # Warm hearth rumble shifted up to 85-240 Hz to eliminate sub-bass wind buffeting.
    sos_low = signal.butter(2, [85.0 / (0.5 * sr), 240.0 / (0.5 * sr)], btype="bandpass", output="sos")
    low = signal.sosfilt(sos_low, white, axis=0)
    low /= float(np.std(low)) + 1e-9

    # Ultra-slow thermal draft (< 0.7 Hz, ~0.22 Hz default) with shallow depth (~0.25).
    draft_hz = float(np.clip(draft_rate_hz, 0.05, 0.45))
    raw_draft = rng.standard_normal((frames, 2))
    cutoff_hz = min(0.65, max(0.15, draft_hz * 2.5))
    sos_draft = signal.butter(2, cutoff_hz / (0.5 * sr), btype="lowpass", output="sos")
    draft = signal.sosfilt(sos_draft, raw_draft, axis=0)
    draft /= float(np.std(draft)) + 1e-9

    t = np.arange(frames, dtype=np.float64) / sr
    ph_l = rng.uniform(0.0, 2.0 * math.pi)
    ph_r = rng.uniform(0.0, 2.0 * math.pi)
    slow_l = 0.12 * np.sin(2.0 * math.pi * draft_hz * t + ph_l)
    slow_r = 0.12 * np.sin(2.0 * math.pi * (draft_hz * 0.87) * t + ph_r)
    draft_env = np.empty((frames, 2), dtype=np.float64)
    draft_env[:, 0] = np.clip(0.88 + 0.14 * np.tanh(draft[:, 0]) + slow_l, 0.55, 1.25)
    draft_env[:, 1] = np.clip(0.88 + 0.14 * np.tanh(draft[:, 1]) + slow_r, 0.55, 1.25)

    out += low * draft_env * convection_gain

    # Very light dry combustion bed so crackles remain dominant foreground.
    if flame_breath_gain > 1e-4:
        sos_br = signal.butter(2, [340.0 / (0.5 * sr), min(3400.0, sr * 0.42) / (0.5 * sr)], btype="bandpass", output="sos")
        breath = signal.sosfilt(sos_br, rng.standard_normal((frames, 2)), axis=0)
        breath /= float(np.std(breath)) + 1e-9
        out += breath * draft_env * flame_breath_gain

    return out


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render close-miked campfire with non-fluttering draft, resin sizzles, and heavy-tailed crackles."""
    del presets
    rng = np.random.default_rng(seed)
    frames = max(1, int(round(duration_sec * sr)))

    convection_gain = float(params.get("convection_gain", 0.055))
    flame_breath_gain = float(params.get("flame_breath_gain", 0.025))
    draft_rate_hz = float(params.get("draft_rate_hz", 0.22))
    sizzle_rate_hz = max(0.0, float(params.get("sizzle_rate_hz", 0.9)))
    sizzle_gain = float(params.get("sizzle_gain", 0.07))

    crackle_base_rate = max(0.1, float(params.get("crackle_base_rate", 6.5)))
    cluster_branching = float(np.clip(params.get("cluster_branching", 0.68), 0.0, 0.84))
    cluster_decay_hz = max(4.0, float(params.get("cluster_decay_hz", 26.0)))
    crackle_tail_alpha = float(np.clip(params.get("crackle_tail_alpha", 2.2), 1.3, 4.5))
    crackle_gain = float(params.get("crackle_gain", 1.05))
    stereo_width = float(np.clip(params.get("stereo_width", 0.72), 0.0, 1.0))
    cinder_density = max(0.0, float(params.get("cinder_density", 24.0)))
    cinder_gain = float(params.get("cinder_gain", 0.09))
    pop_probability = float(np.clip(params.get("pop_probability", 0.14), 0.0, 0.6))

    out = _build_convection_bed(frames, sr, rng, convection_gain, draft_rate_hz, flame_breath_gain)

    # Intermittent localized sap/resin sizzle bursts.
    _render_sizzles(out, sr, rng, sizzle_rate_hz, sizzle_gain, stereo_width)

    # 8-mode dry hardwood cavity resonance profile: [freq_hz, decay_ms, amp].
    default_wood_modes = [
        [340.0, 14.0, 0.34],
        [540.0, 12.0, 0.32],
        [860.0, 10.0, 0.30],
        [1280.0, 8.0, 0.28],
        [1890.0, 5.8, 0.24],
        [2640.0, 4.4, 0.20],
        [3650.0, 3.2, 0.16],
        [4920.0, 2.4, 0.12],
    ]
    base_modes = np.asarray(params.get("wood_modes", default_wood_modes), dtype=np.float64)

    # Sample self-exciting Hawkes cascade events.
    ev_times, is_child = _sample_hawkes_events(
        duration_sec=duration_sec,
        base_rate=crackle_base_rate,
        branching=cluster_branching,
        decay_hz=cluster_decay_hz,
        seed=seed + 17,
    )
    if ev_times.size > 0:
        ev_samples = np.floor(ev_times * sr).astype(np.int64)
        # Heavy-tailed Pareto amplitude distribution: many delicate snaps, rare punchy pops.
        pareto_raw = (rng.pareto(crackle_tail_alpha, size=ev_times.size) + 1.0) * 0.22
        powers = np.clip(pareto_raw, 0.12, 3.2) * crackle_gain
        powers = np.where(is_child > 0.5, powers * 0.68, powers)

        # Occasional dramatic resin-pocket mini-pop.
        pops = (rng.random(ev_times.size) < pop_probability) & (is_child < 0.5)
        powers = np.where(pops, np.clip(powers * rng.uniform(1.6, 2.4, size=ev_times.size), 0.12, 3.2 * crackle_gain), powers)

        pitch_scales = rng.uniform(0.78, 1.48, size=ev_times.size)
        pitch_scales = np.where(is_child > 0.5, pitch_scales * 1.18, pitch_scales)
        pitch_scales = np.where(pops, rng.uniform(0.72, 1.02, size=ev_times.size), pitch_scales)

        pans = rng.uniform(-stereo_width, stereo_width, size=ev_times.size)

        # Brighter crisp dry fracture bandpass (650 - 10500 Hz).
        raw_n = rng.standard_normal(frames)
        sos_snap = signal.butter(2, [650.0 / (0.5 * sr), min(10500.0, sr * 0.44) / (0.5 * sr)], btype="bandpass", output="sos")
        shock_noise = signal.sosfilt(sos_snap, raw_n)
        shock_noise /= float(np.std(shock_noise)) + 1e-9

        _render_wood_pops(out, sr, ev_samples, powers, pitch_scales, pans, base_modes, shock_noise)

    # Fine glowing-charcoal micro-cinder ticks.
    n_cinders = int(rng.poisson(cinder_density * duration_sec))
    if n_cinders > 0 and cinder_gain > 1e-4:
        c_samples = rng.integers(0, frames, size=n_cinders, dtype=np.int64)
        c_amps = np.clip((rng.pareto(2.4, size=n_cinders) + 1.0) * 0.28, 0.10, 1.5) * cinder_gain
        c_pans = rng.uniform(-stereo_width, stereo_width, size=n_cinders)
        c_freqs = rng.uniform(2800.0, min(9200.0, sr * 0.42), size=n_cinders)
        _render_cinders(out, sr, c_samples, c_amps, c_pans, c_freqs)

    if channels == 1:
        return (0.5 * (out[:, 0] + out[:, 1]))[:, np.newaxis].astype(np.float32)
    return out.astype(np.float32)
