"""Texture skinning plugins: deterministic physical Micro-IR, optional RAVE slot, and air enhancer."""

from __future__ import annotations

import math
import os
from typing import Any, Dict

import numpy as np
from scipy import signal

_MICRO_IR_SPECS: Dict[str, Dict[str, Any]] = {
    "chest_cavity": {
        "dur_ms": 62.0,
        "seed": 7011,
        "modes": [(98.0, 38.0, 1.0), (154.0, 30.0, 0.85), (228.0, 22.0, 0.62), (345.0, 16.0, 0.38)],
        "noise_lp_hz": 680.0,
        "noise_amt": 0.16,
        "decay_ms": 22.0,
    },
    "reptile_throat": {
        "dur_ms": 48.0,
        "seed": 7022,
        "modes": [(172.0, 26.0, 0.9), (318.0, 20.0, 0.82), (610.0, 15.0, 0.65), (1040.0, 11.0, 0.42)],
        "noise_lp_hz": 2100.0,
        "noise_amt": 0.24,
        "decay_ms": 17.0,
    },
    "hollow_wood": {
        "dur_ms": 44.0,
        "seed": 7033,
        "modes": [(255.0, 28.0, 0.95), (520.0, 21.0, 0.78), (940.0, 15.0, 0.56), (1680.0, 11.0, 0.34)],
        "noise_lp_hz": 2400.0,
        "noise_amt": 0.14,
        "decay_ms": 15.0,
    },
    "flint_stone": {
        "dur_ms": 26.0,
        "seed": 7044,
        "modes": [(890.0, 14.0, 0.75), (1740.0, 11.0, 0.9), (3120.0, 8.5, 0.72), (5680.0, 6.0, 0.48)],
        "noise_lp_hz": 9000.0,
        "noise_amt": 0.22,
        "decay_ms": 9.0,
    },
    "chitin_shell": {
        "dur_ms": 34.0,
        "seed": 7055,
        "modes": [(940.0, 18.0, 0.82), (1620.0, 14.0, 0.9), (2690.0, 10.0, 0.68), (4320.0, 7.5, 0.44)],
        "noise_lp_hz": 6800.0,
        "noise_amt": 0.19,
        "decay_ms": 11.0,
    },
}

_MICRO_IR_CACHE: Dict[tuple[str, int], np.ndarray] = {}


def list_micro_ir_presets() -> list[str]:
    return sorted(_MICRO_IR_SPECS.keys())


def generate_micro_ir(preset_name: str, sr: int = 44100) -> np.ndarray:
    """Synthesize a deterministic, energy-normalized short physical body impulse response."""
    key = (str(preset_name), int(sr))
    if key in _MICRO_IR_CACHE:
        return _MICRO_IR_CACHE[key]
    if preset_name not in _MICRO_IR_SPECS:
        raise ValueError(
            f"Unknown Micro-IR preset '{preset_name}'. Expected one of: {', '.join(list_micro_ir_presets())}"
        )

    spec = _MICRO_IR_SPECS[preset_name]
    frames = max(64, int(round(spec["dur_ms"] * 1e-3 * sr)))
    t = np.arange(frames, dtype=np.float64) / sr
    rng = np.random.default_rng(int(spec["seed"]))

    ir = np.zeros(frames, dtype=np.float64)
    for freq_hz, t60_ms, amp in spec["modes"]:
        if freq_hz >= sr * 0.45:
            continue
        tau = max(1e-3, (t60_ms * 1e-3) / 6.907755)
        phase = float(rng.uniform(0.0, 0.35))
        ir += amp * np.sin(2.0 * math.pi * freq_hz * t + phase) * np.exp(-t / tau)

    # Sparse damped micro-reflections for organic texture.
    noise = rng.standard_normal(frames)
    lp_hz = min(float(spec["noise_lp_hz"]), sr * 0.45)
    sos = signal.butter(2, lp_hz / (0.5 * sr), btype="lowpass", output="sos")
    noise = signal.sosfilt(sos, noise)
    noise_env = np.exp(-t / max(1e-3, (float(spec["decay_ms"]) * 1e-3) / 3.0))
    ir += float(spec["noise_amt"]) * noise * noise_env

    # Smooth 0.5ms onset & tail taper to eliminate pre-ring/truncation clicks.
    fi = min(frames // 4, max(2, int(round(0.0005 * sr))))
    fo = min(frames // 3, max(4, int(round(0.004 * sr))))
    ir[:fi] *= np.linspace(0.0, 1.0, fi)
    ir[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))

    norm = float(np.sqrt(np.sum(ir * ir))) + 1e-12
    ir = (ir / norm).astype(np.float32)
    _MICRO_IR_CACHE[key] = ir
    return ir


def _split_crossover(x: np.ndarray, sr: int, cutoff_hz: float) -> tuple[np.ndarray, np.ndarray]:
    nyq = 0.5 * sr
    fc = max(40.0, min(float(cutoff_hz), nyq * 0.8))
    sos_lp = signal.butter(4, fc / nyq, btype="lowpass", output="sos")
    sos_hp = signal.butter(4, fc / nyq, btype="highpass", output="sos")
    low = signal.sosfiltfilt(sos_lp, x, axis=0) if x.shape[0] > 32 else signal.sosfilt(sos_lp, x, axis=0)
    high = signal.sosfiltfilt(sos_hp, x, axis=0) if x.shape[0] > 32 else signal.sosfilt(sos_hp, x, axis=0)
    return low, high


def _convolve_signal(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for ch in range(x.shape[1]):
        conv = signal.fftconvolve(x[:, ch], ir.astype(np.float64), mode="full")[: x.shape[0]]
        out[:, ch] = conv
    return out


def apply_micro_ir(
    audio: np.ndarray,
    sr: int,
    preset_name: str,
    wet_mix: float = 0.32,
    sub_dry_hz: float = 140.0,
) -> np.ndarray:
    """Convolve mid/high band with a physical body Micro-IR while keeping sub-bass phase-locked."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    wet_amt = float(np.clip(wet_mix, 0.0, 1.0))
    if wet_amt <= 1e-4 or arr.shape[0] < 16:
        return arr.astype(np.float32)

    ir = generate_micro_ir(preset_name, sr=sr)
    if sub_dry_hz > 20.0:
        low, high = _split_crossover(arr, sr, sub_dry_hz)
        wet_high = _convolve_signal(high, ir)
        # Level-match convolved band to dry band RMS.
        h_rms = float(np.sqrt(np.mean(high * high))) + 1e-12
        w_rms = float(np.sqrt(np.mean(wet_high * wet_high))) + 1e-12
        wet_high *= h_rms / w_rms
        out = low + (1.0 - wet_amt) * high + wet_amt * wet_high
    else:
        wet = _convolve_signal(arr, ir)
        a_rms = float(np.sqrt(np.mean(arr * arr))) + 1e-12
        w_rms = float(np.sqrt(np.mean(wet * wet))) + 1e-12
        wet *= a_rms / w_rms
        out = (1.0 - wet_amt) * arr + wet_amt * wet
    return out.astype(np.float32)


def apply_rave_texture(
    audio: np.ndarray,
    sr: int,
    checkpoint_path: str,
    wet_mix: float = 0.45,
    sub_dry_hz: float = 150.0,
    model_sr: int = 48000,
) -> np.ndarray:
    """Optional TorchScript RAVE timbre-transfer slot keeping <sub_dry_hz strictly procedural dry."""
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return np.asarray(audio, dtype=np.float32)
    try:
        import torch
    except ImportError:
        return np.asarray(audio, dtype=np.float32)

    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    wet_amt = float(np.clip(wet_mix, 0.0, 1.0))
    if wet_amt <= 1e-4:
        return arr.astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(checkpoint_path, map_location=device)
    model.eval()

    low, high = _split_crossover(arr, sr, sub_dry_hz)
    mono_h = np.mean(high, axis=1)
    if sr != model_sr:
        inp = signal.resample_poly(mono_h, model_sr, sr).astype(np.float32)
    else:
        inp = mono_h.astype(np.float32)

    with torch.no_grad():
        tensor_in = torch.from_numpy(inp).to(device).view(1, 1, -1)
        tensor_out = model(tensor_in)
        wet_mono = tensor_out.squeeze().detach().cpu().numpy().astype(np.float64)

    if sr != model_sr:
        wet_mono = signal.resample_poly(wet_mono, sr, model_sr)
    if wet_mono.size > arr.shape[0]:
        wet_mono = wet_mono[: arr.shape[0]]
    elif wet_mono.size < arr.shape[0]:
        wet_mono = np.pad(wet_mono, (0, arr.shape[0] - wet_mono.size))

    h_rms = float(np.sqrt(np.mean(high * high))) + 1e-12
    w_rms = float(np.sqrt(np.mean(wet_mono * wet_mono))) + 1e-12
    wet_mono *= h_rms / w_rms
    wet = np.repeat(wet_mono[:, np.newaxis], arr.shape[1], axis=1)
    out = low + (1.0 - wet_amt) * high + wet_amt * wet
    return out.astype(np.float32)


def apply_air_enhancer(
    audio: np.ndarray,
    sr: int,
    amount: float = 0.20,
    cutoff_hz: float = 7500.0,
) -> np.ndarray:
    """Fast, loop-safe envelope-gated harmonic air exciter above cutoff_hz."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 1e-4 or sr < 18000 or arr.shape[0] < 32:
        return arr.astype(np.float32)

    nyq = 0.5 * sr
    fc = min(max(3000.0, float(cutoff_hz)), nyq * 0.8)
    sos_mid = signal.butter(2, [max(1000.0, fc * 0.35) / nyq, fc / nyq], btype="bandpass", output="sos")
    mid = signal.sosfilt(sos_mid, arr, axis=0)
    harm = np.tanh(mid * 2.6) - mid * 0.65
    sos_air = signal.butter(2, fc / nyq, btype="highpass", output="sos")
    air = signal.sosfilt(sos_air, harm, axis=0)
    # Envelope-gate harmonic air by mid-band RMS so silence never gets hiss.
    env = np.abs(mid)
    win = max(8, int(round(0.01 * sr)))
    kernel = np.ones(win, dtype=np.float64) / win
    gate = np.stack([np.convolve(env[:, c], kernel, mode="same") for c in range(arr.shape[1])], axis=1)
    gate = np.clip(gate / (float(np.percentile(gate, 95)) + 1e-9), 0.0, 1.0)
    return (arr + air * gate * amt * 0.45).astype(np.float32)


def apply_texture_chain(
    audio: np.ndarray,
    sr: int,
    texture_cfg: Dict[str, Any] | str | None,
) -> np.ndarray:
    """Apply optional texture skinning chain (Micro-IR, RAVE .ts, and/or air enhancer)."""
    if not texture_cfg:
        return np.asarray(audio, dtype=np.float32)
    if isinstance(texture_cfg, str):
        return apply_micro_ir(audio, sr, texture_cfg)

    out = np.asarray(audio, dtype=np.float32)
    ir_preset = texture_cfg.get("micro_ir")
    if ir_preset:
        out = apply_micro_ir(
            out,
            sr,
            preset_name=str(ir_preset),
            wet_mix=float(texture_cfg.get("wet_mix", 0.32)),
            sub_dry_hz=float(texture_cfg.get("sub_dry_hz", 140.0)),
        )
    rave_ckpt = texture_cfg.get("rave_checkpoint")
    if rave_ckpt:
        out = apply_rave_texture(
            out,
            sr,
            checkpoint_path=str(rave_ckpt),
            wet_mix=float(texture_cfg.get("rave_wet_mix", 0.45)),
            sub_dry_hz=float(texture_cfg.get("sub_dry_hz", 150.0)),
        )
    air_amt = float(texture_cfg.get("air_enhance", 0.0))
    if air_amt > 1e-4:
        out = apply_air_enhancer(
            out,
            sr,
            amount=air_amt,
            cutoff_hz=float(texture_cfg.get("air_cutoff_hz", 7500.0)),
        )
    return out
