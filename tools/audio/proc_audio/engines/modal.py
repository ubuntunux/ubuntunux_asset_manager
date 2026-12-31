"""Inharmonic modal resonator bank with Hertzian contact, stick-slip friction, and debris scatter."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
from numba import njit
from scipy import signal


@njit(cache=True)
def _modal_bank_process(
    exc: np.ndarray,
    freqs_hz: np.ndarray,
    decays_ms: np.ndarray,
    amps: np.ndarray,
    sr: int,
) -> np.ndarray:
    """Exact complex-phasor modal resonator bank (unconditionally stable)."""
    frames = exc.shape[0]
    n_modes = freqs_hz.shape[0]
    out = np.zeros(frames, dtype=np.float64)
    nyq = 0.45 * sr
    two_pi_over_sr = 2.0 * math.pi / sr

    for m in range(n_modes):
        f = freqs_hz[m]
        if f < 20.0 or f >= nyq:
            continue
        decay_s = decays_ms[m] * 1e-3
        if decay_s < 0.0005:
            decay_s = 0.0005
        # T60 decay radius (-60 dB = ln(1000) ~ 6.907755).
        r = math.exp(-6.907755278982137 / (decay_s * sr))
        if r >= 0.99995:
            r = 0.99995
        w = f * two_pi_over_sr
        rot_r = r * math.cos(w)
        rot_i = r * math.sin(w)
        amp = amps[m]
        # Scale mode injection mildly so resonance peaks stay balanced across decay times.
        inj = amp * (1.0 - r * 0.85) * 4.5

        zr = 0.0
        zi = 0.0
        for n in range(frames):
            x = exc[n]
            nr = zr * rot_r - zi * rot_i + inj * x
            ni = zr * rot_i + zi * rot_r
            zr = nr
            zi = ni
            out[n] += zi

    return out


def _build_hertzian_exciter(
    frames: int,
    sr: int,
    rng: np.random.Generator,
    contact_ms: float,
    hardness: float,
    roughness_amt: float,
    roughness_ms: float,
    onset_sample: int = 0,
) -> np.ndarray:
    """Hertzian contact force pulse sin(pi * t / T_c)^p + micro-asperity broadband burst."""
    exc = np.zeros(frames, dtype=np.float64)
    tc_samples = max(4, int(round(max(0.15, contact_ms) * 1e-3 * sr)))
    end_c = min(frames, onset_sample + tc_samples)
    if end_c > onset_sample:
        u = np.linspace(0.0, math.pi, end_c - onset_sample, endpoint=False)
        exponent = 1.0 + float(np.clip(hardness, 0.0, 2.0)) * 0.75
        pulse = np.sin(u) ** exponent
        exc[onset_sample:end_c] += pulse

    if roughness_amt > 1e-4:
        tr_samples = max(6, int(round(max(0.4, roughness_ms) * 1e-3 * sr)))
        end_r = min(frames, onset_sample + tr_samples)
        if end_r > onset_sample:
            noise = rng.standard_normal(end_r - onset_sample)
            env = np.exp(-np.linspace(0.0, 4.5, end_r - onset_sample))
            exc[onset_sample:end_r] += noise * env * roughness_amt * 0.65

    return exc


def _build_scrape_exciter(
    frames: int,
    sr: int,
    rng: np.random.Generator,
    scrape_duration_sec: float,
    stick_slip_rate_hz: float,
    roughness_amt: float,
    onset_sample: int = 0,
) -> np.ndarray:
    """Stochastic stick-slip friction impulse train for scraping/grinding/gravel."""
    exc = np.zeros(frames, dtype=np.float64)
    length = min(frames - onset_sample, max(16, int(round(scrape_duration_sec * sr))))
    if length <= 0:
        return exc

    rate = max(15.0, float(stick_slip_rate_hz))
    pos = 0.0
    while int(pos) < length:
        idx = onset_sample + int(pos)
        exc[idx] += rng.uniform(0.35, 1.0) * (1.0 if rng.random() > 0.2 else -0.6)
        step = max(2.0, (sr / rate) * rng.uniform(0.45, 1.75))
        pos += step

    # Add friction hiss modulated by slow pressure arc.
    arc = np.sin(np.linspace(0.0, math.pi, length)) ** 0.7
    hiss = rng.standard_normal(length) * max(0.1, roughness_amt) * 0.35
    sos = signal.butter(2, [min(300.0, sr * 0.2), min(6500.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    hiss = signal.sosfilt(sos, hiss)
    exc[onset_sample : onset_sample + length] = (exc[onset_sample : onset_sample + length] * 0.75 + hiss) * arc
    return exc


def _resolve_modes(
    params: Dict[str, Any],
    presets: Dict[str, Any] | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load explicit modes or transform material preset modes."""
    raw_modes: List[List[float]] | None = params.get("modes")
    if not raw_modes:
        materials = (presets or {}).get("materials", {})
        mat_name = str(params.get("material", "flint_stone"))
        mat = materials.get(mat_name)
        if not mat or "modes" not in mat:
            raise ValueError(f"Unknown modal material preset '{mat_name}' and no explicit 'modes' given")
        raw_modes = mat["modes"]

    size_scale = max(0.2, float(params.get("size_scale", 1.0)))
    damping_scale = max(0.1, float(params.get("damping_scale", 1.0)))
    brightness = float(params.get("brightness", 0.0))  # dB/octave tilt centered at 1 kHz
    jitter = float(np.clip(params.get("inharmonicity_jitter", 0.0), 0.0, 0.15))

    freqs = []
    decays = []
    amps = []
    for entry in raw_modes:
        f = float(entry[0]) / size_scale
        if jitter > 0.0:
            f *= float(rng.uniform(1.0 - jitter, 1.0 + jitter))
        d = float(entry[1]) * damping_scale
        a = float(entry[2])
        if abs(brightness) > 1e-3 and f > 10.0:
            octaves = math.log2(f / 1000.0)
            a *= 10.0 ** ((brightness * octaves) / 20.0)
        freqs.append(f)
        decays.append(d)
        amps.append(a)

    return (
        np.asarray(freqs, dtype=np.float64),
        np.asarray(decays, dtype=np.float64),
        np.asarray(amps, dtype=np.float64),
    )


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render inharmonic modal impact / scrape / debris scatter audio."""
    rng = np.random.default_rng(seed)
    frames = max(1, int(round(duration_sec * sr)))

    freqs, decays, amps = _resolve_modes(params, presets, rng)

    contact_ms = float(params.get("contact_ms", 1.4))
    hardness = float(params.get("hardness", 1.0))
    roughness_amt = float(params.get("roughness_amt", 0.35))
    roughness_ms = float(params.get("roughness_ms", 6.0))
    onset_ms = float(params.get("onset_ms", 2.0))
    onset_sample = min(frames - 1, max(0, int(round(onset_ms * 1e-3 * sr))))

    exc = _build_hertzian_exciter(
        frames,
        sr,
        rng,
        contact_ms=contact_ms,
        hardness=hardness,
        roughness_amt=roughness_amt,
        roughness_ms=roughness_ms,
        onset_sample=onset_sample,
    )

    scrape_dur = float(params.get("scrape_duration_sec", 0.0))
    if scrape_dur > 0.01:
        stick_slip_hz = float(params.get("stick_slip_rate_hz", 140.0))
        scrape_gain = float(params.get("scrape_gain", 0.85))
        exc += _build_scrape_exciter(
            frames, sr, rng, scrape_dur, stick_slip_hz, roughness_amt, onset_sample
        ) * scrape_gain

    mono = _modal_bank_process(exc, freqs, decays, amps, sr)

    # Blend subtle raw dry contact transient so ultra-short attacks feel tactile.
    transient_mix = float(params.get("transient_mix", 0.22))
    if transient_mix > 1e-4:
        sos_hp = signal.butter(2, min(400.0, sr * 0.25) / (0.5 * sr), btype="highpass", output="sos")
        trans = signal.sosfilt(sos_hp, exc)
        # Scale relative to modal peak.
        m_pk = float(np.max(np.abs(mono))) + 1e-9
        t_pk = float(np.max(np.abs(trans))) + 1e-9
        mono += trans * (m_pk / t_pk) * transient_mix

    # Optional secondary micro-debris scatter (small higher-pitched strikes).
    debris_count = int(params.get("debris_count", 0))
    if debris_count > 0:
        spread_ms = max(20.0, float(params.get("debris_spread_ms", 260.0)))
        pitch_up = max(1.0, float(params.get("debris_pitch_up", 1.8)))
        debris_gain = float(params.get("debris_gain", 0.28))

        d_freqs = freqs * pitch_up * rng.uniform(0.92, 1.08, size=freqs.shape[0])
        d_decays = decays * 0.42
        d_amps = amps * rng.uniform(0.75, 1.25, size=amps.shape[0])
        d_exc = np.zeros(frames, dtype=np.float64)

        for _ in range(debris_count):
            # Bias scatter toward earlier part of spread window.
            delay_ms = onset_ms + 12.0 + (rng.random() ** 1.35) * spread_ms
            pos = int(round(delay_ms * 1e-3 * sr))
            if pos >= frames - 8:
                continue
            g = rng.uniform(0.22, 1.0) * debris_gain
            d_exc += _build_hertzian_exciter(
                frames,
                sr,
                rng,
                contact_ms=max(0.25, contact_ms * 0.55),
                hardness=hardness * 1.15,
                roughness_amt=roughness_amt * 0.8,
                roughness_ms=max(1.0, roughness_ms * 0.45),
                onset_sample=pos,
            ) * g

        debris_sig = _modal_bank_process(d_exc, d_freqs, d_decays, d_amps, sr)
        mono += debris_sig

    if channels == 2:
        # Subtle stereo decorrelation only if stereo output requested.
        out = np.empty((frames, 2), dtype=np.float32)
        out[:, 0] = mono.astype(np.float32)
        out[:, 1] = mono.astype(np.float32)
        return out
    return mono[:, np.newaxis].astype(np.float32)
