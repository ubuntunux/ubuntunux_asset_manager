#!/usr/bin/env python3
"""Closed-loop procedural audio pipeline: SC NRT -> Python Critic -> Polish/Rust Cook -> Audit (`ADR-013`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

_AUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_ROOT = os.path.dirname(os.path.dirname(_AUDIO_DIR))
if _AUDIO_DIR not in sys.path:
    sys.path.insert(0, _AUDIO_DIR)

from dsp_core import (  # noqa: E402
    AudioStats,
    ensure_channels,
    make_seamless_loop,
    master_audio_lufs,
    measure_lufs,
    outdoor_space,
    polish_audio,
    read_audio,
    validate_audio_file,
    write_audio,
)

SC_ERROR_PATTERN = re.compile(r"(?:ERROR:|Parse error|PrimitiveFailedError|FAILURE IN SERVER)")

BAND_EDGES: tuple[tuple[str, float, float], ...] = (
    ("sub_db", 20.0, 100.0),
    ("low_db", 100.0, 400.0),
    ("mid_db", 400.0, 2000.0),
    ("presence_db", 2000.0, 6000.0),
    ("air_db", 6000.0, 16000.0),
)

CATEGORY_PROFILES: dict[str, dict[str, Any]] = {
    "ambient": {
        "target_lufs": -22.0,
        "allow_tonal": False,
        "max_tonal_spike_db": 16.0,
        "min_temporal_std_db": 0.35,
        "max_seam": 0.04,
        "min_active_ratio": 0.80,
    },
    "creature": {
        "target_lufs": -16.0,
        "allow_tonal": False,
        "max_tonal_spike_db": 26.0,
        "min_temporal_std_db": 0.8,
        "max_seam": 0.05,
        "min_active_ratio": 0.15,
    },
    "vocal": {
        "target_lufs": -16.0,
        "allow_tonal": True,
        "max_tonal_spike_db": 36.0,
        "min_temporal_std_db": 0.6,
        "max_seam": 0.05,
        "min_active_ratio": 0.15,
    },
    "sfx": {
        "target_lufs": -15.0,
        "allow_tonal": False,
        "max_tonal_spike_db": 26.0,
        "min_temporal_std_db": 0.4,
        "max_seam": 0.05,
        "min_active_ratio": 0.08,
    },
    "ui": {
        "target_lufs": -18.0,
        "allow_tonal": True,
        "max_tonal_spike_db": 38.0,
        "min_temporal_std_db": 0.2,
        "max_seam": 0.05,
        "min_active_ratio": 0.08,
    },
}


@dataclass
class SCRenderResult:
    ok: bool
    returncode: int
    out_wav: str
    duration_s: float = 0.0
    sr: int = 0
    channels: int = 0
    errors: list[str] = field(default_factory=list)
    log_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class CritiqueReport:
    path: str
    category: str
    is_loop: bool
    ok: bool
    duration_s: float
    sr: int
    channels: int
    peak: float
    peak_db: float
    rms_db: float
    lufs: float
    crest_db: float
    dc_offset: float
    active_ratio: float
    seam_diff: float
    stereo_corr: float | None
    lr_balance_db: float | None
    bands_db: dict[str, float]
    spectral_centroid_hz: float
    spectral_rolloff85_hz: float
    max_tonal_spike_db: float
    max_tonal_spike_hz: float
    temporal_rms_std_db: float
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    ref_band_delta_db: dict[str, float] | None = None
    ref_centroid_ratio: float | None = None
    ref_crest_delta_db: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def format_text(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"[{status}] {self.path} (category={self.category}, loop={self.is_loop})",
            (
                f"  format: {self.sr}Hz {self.channels}ch {self.duration_s:.3f}s | "
                f"peak={self.peak:.3f} ({self.peak_db:.1f}dBFS) rms={self.rms_db:.1f}dB "
                f"lufs={self.lufs:.1f} crest={self.crest_db:.1f}dB dc={self.dc_offset:.5f}"
            ),
            (
                f"  activity={self.active_ratio:.2f} temp_std={self.temporal_rms_std_db:.2f}dB "
                f"seam={self.seam_diff:.4f} centroid={self.spectral_centroid_hz:.0f}Hz "
                f"rolloff85={self.spectral_rolloff85_hz:.0f}Hz"
            ),
            (
                f"  tonal_spike={self.max_tonal_spike_db:.1f}dB @ {self.max_tonal_spike_hz:.0f}Hz"
                + (
                    f" | stereo_corr={self.stereo_corr:.2f} lr_bal={self.lr_balance_db:+.1f}dB"
                    if self.stereo_corr is not None and self.lr_balance_db is not None
                    else ""
                )
            ),
            "  bands_rel_db: " + " ".join(f"{k.replace('_db', '')}={v:+.1f}" for k, v in self.bands_db.items()),
        ]
        if self.ref_band_delta_db is not None:
            lines.append(
                "  ref_delta_db: "
                + " ".join(f"{k.replace('_db', '')}={v:+.1f}" for k, v in self.ref_band_delta_db.items())
                + f" centroid_ratio={self.ref_centroid_ratio:.2f} crest_delta={self.ref_crest_delta_db:+.1f}dB"
            )
        if self.issues:
            lines.append("  issues: " + ", ".join(self.issues))
        if self.warnings:
            lines.append("  warnings: " + ", ".join(self.warnings))
        if self.recommendations:
            lines.append("  recommendations:")
            for rec in self.recommendations:
                lines.append(f"    - {rec}")
        return "\n".join(lines)


def _tail_lines(text: str, max_lines: int = 30) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def run_sc_nrt(
    scd_path: str,
    out_wav: str,
    params: dict[str, Any] | str | None = None,
    timeout: int = 120,
    extra_env: dict[str, str] | None = None,
) -> SCRenderResult:
    """Stage 1: Run a headless SuperCollider NRT script to render a 32-bit float WAV."""
    abs_scd = os.path.abspath(scd_path)
    abs_out = os.path.abspath(out_wav)
    if not os.path.isfile(abs_scd):
        return SCRenderResult(
            ok=False,
            returncode=-1,
            out_wav=abs_out,
            errors=[f"SC script is not a regular file: {abs_scd}"],
        )

    out_dir = os.path.dirname(abs_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(abs_out):
        os.remove(abs_out)

    with tempfile.TemporaryDirectory(prefix="ubx_sc_") as td:
        xdg_cfg = os.path.join(td, "xdg_cfg")
        os.makedirs(xdg_cfg, exist_ok=True)

        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["XDG_CONFIG_HOME"] = xdg_cfg
        env["SC_OUT_WAV"] = abs_out

        if isinstance(params, dict):
            params_path = os.path.join(td, "params.json")
            with open(params_path, "w", encoding="utf-8") as fh:
                json.dump(params, fh, indent=2)
            env["SC_PARAMS_JSON"] = params_path
        elif isinstance(params, str) and params:
            abs_params = os.path.abspath(params)
            if not os.path.isfile(abs_params):
                return SCRenderResult(
                    ok=False,
                    returncode=-1,
                    out_wav=abs_out,
                    errors=[f"Params JSON file not found: {abs_params}"],
                )
            env["SC_PARAMS_JSON"] = abs_params

        if extra_env:
            env.update(extra_env)

        sclang_bin = "/usr/bin/sclang" if os.path.isfile("/usr/bin/sclang") else "sclang"
        try:
            proc = subprocess.run(
                [sclang_bin, abs_scd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            combined = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
            return SCRenderResult(
                ok=False,
                returncode=-2,
                out_wav=abs_out,
                errors=[f"sclang timed out after {timeout}s (check top-of-block var declarations and 0.exit)"],
                log_tail=_tail_lines(combined),
            )
        except FileNotFoundError:
            return SCRenderResult(
                ok=False,
                returncode=-3,
                out_wav=abs_out,
                errors=["sclang executable not found on PATH"],
            )

    combined_log = (proc.stdout + "\n" + proc.stderr).strip()
    sc_errors = [ln.strip() for ln in combined_log.splitlines() if SC_ERROR_PATTERN.search(ln)]
    if proc.returncode != 0:
        sc_errors.append(f"sclang exited with status {proc.returncode}")

    if not os.path.isfile(abs_out) or os.path.getsize(abs_out) <= 44:
        sc_errors.append(f"Output WAV missing or empty: {abs_out}")
        return SCRenderResult(
            ok=False,
            returncode=proc.returncode,
            out_wav=abs_out,
            errors=sc_errors,
            log_tail=_tail_lines(combined_log),
        )

    try:
        data, sr = read_audio(abs_out)
    except Exception as exc:
        sc_errors.append(f"Failed to read output WAV: {exc}")
        return SCRenderResult(
            ok=False,
            returncode=proc.returncode,
            out_wav=abs_out,
            errors=sc_errors,
            log_tail=_tail_lines(combined_log),
        )

    frames, ch = data.shape
    if frames == 0:
        sc_errors.append("Output WAV contains zero frames")

    return SCRenderResult(
        ok=len(sc_errors) == 0,
        returncode=proc.returncode,
        out_wav=abs_out,
        duration_s=frames / max(1, sr),
        sr=sr,
        channels=ch,
        errors=sc_errors,
        log_tail=_tail_lines(combined_log),
    )


def _compute_spectral_metrics(
    mono: np.ndarray,
    sr: int,
) -> tuple[dict[str, float], float, float, float, float]:
    """Compute relative band energies, centroid, 85% rolloff, and max tonal spike."""
    frames = len(mono)
    default_bands = {name: -60.0 for name, _, _ in BAND_EDGES}
    if frames < 16 or float(np.sum(mono * mono)) <= 1e-18:
        return default_bands, 0.0, 0.0, 0.0, 0.0

    nperseg = min(4096, max(256, 2 ** int(math.floor(math.log2(max(256, frames // 4))))))
    nperseg = min(nperseg, frames)
    freqs, psd = signal.welch(mono.astype(np.float64), fs=sr, nperseg=nperseg, scaling="density")
    psd = np.maximum(psd, 1e-24)

    total_mask = (freqs >= 20.0) & (freqs <= min(16000.0, sr * 0.49))
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_energy = float(np.sum(psd[total_mask]) * df) if np.any(total_mask) else float(np.sum(psd) * df)
    total_energy = max(total_energy, 1e-24)

    bands_db: dict[str, float] = {}
    for name, f_lo, f_hi in BAND_EDGES:
        hi = min(f_hi, sr * 0.49)
        mask = (freqs >= f_lo) & (freqs < hi)
        if np.any(mask):
            e = float(np.sum(psd[mask]) * df)
            bands_db[name] = 10.0 * math.log10(max(e / total_energy, 1e-8))
        else:
            bands_db[name] = -80.0

    spec_mag = np.sqrt(psd[total_mask])
    spec_freqs = freqs[total_mask]
    mag_sum = float(np.sum(spec_mag))
    centroid_hz = float(np.sum(spec_freqs * spec_mag) / mag_sum) if mag_sum > 1e-12 else 0.0

    cum_e = np.cumsum(psd[total_mask])
    if cum_e.size > 0 and cum_e[-1] > 0.0:
        idx85 = int(np.searchsorted(cum_e, 0.85 * cum_e[-1]))
        rolloff85_hz = float(spec_freqs[min(idx85, len(spec_freqs) - 1)])
    else:
        rolloff85_hz = 0.0

    tonal_mask = (freqs >= 200.0) & (freqs <= min(10000.0, sr * 0.48))
    tonal_freqs = freqs[tonal_mask]
    tonal_db = 10.0 * np.log10(psd[tonal_mask] + 1e-24)
    max_spike_db = 0.0
    max_spike_hz = 0.0
    if tonal_db.size >= 5:
        k = int(round(600.0 / max(df, 1e-3)))
        k = max(5, min(31, k))
        if k % 2 == 0:
            k += 1
        if k >= tonal_db.size:
            k = tonal_db.size if tonal_db.size % 2 == 1 else tonal_db.size - 1
        if k >= 5:
            baseline = signal.medfilt(tonal_db, kernel_size=k)
            diff = tonal_db - baseline
            peak_idx = int(np.argmax(diff))
            max_spike_db = float(diff[peak_idx])
            max_spike_hz = float(tonal_freqs[peak_idx])

    return bands_db, centroid_hz, rolloff85_hz, max_spike_db, max_spike_hz


def _block_rms_db(mono: np.ndarray, sr: int, block_s: float) -> np.ndarray:
    block_n = max(16, int(round(sr * block_s)))
    if len(mono) < block_n:
        rms = math.sqrt(float(np.mean(mono * mono)) + 1e-18)
        return np.asarray([20.0 * math.log10(max(rms, 1e-9))], dtype=np.float64)
    n_blocks = len(mono) // block_n
    reshaped = mono[: n_blocks * block_n].reshape(n_blocks, block_n)
    rms_vals = np.sqrt(np.mean(reshaped * reshaped, axis=1) + 1e-18)
    return 20.0 * np.log10(np.maximum(rms_vals, 1e-9))


def critique_audio(
    path: str,
    category: str = "sfx",
    is_loop: bool = False,
    expected_channels: int | None = None,
    ref_path: str | None = None,
    target_lufs: float | None = None,
    allow_tonal: bool | None = None,
) -> CritiqueReport:
    """Stage 2: Quantitative acoustic critique with actionable SC revision hints."""
    if category not in CATEGORY_PROFILES:
        raise ValueError(f"Unknown category '{category}'. Expected one of: {', '.join(CATEGORY_PROFILES)}")
    profile = CATEGORY_PROFILES[category]
    eff_allow_tonal = bool(profile["allow_tonal"] if allow_tonal is None else allow_tonal)
    eff_target_lufs = float(profile["target_lufs"] if target_lufs is None else target_lufs)

    data, sr = read_audio(path)
    frames, ch = data.shape
    dur_s = frames / max(1, sr)
    issues: list[str] = []
    warnings: list[str] = []
    recs: list[str] = []

    if frames == 0 or not np.all(np.isfinite(data)):
        return CritiqueReport(
            path=path,
            category=category,
            is_loop=is_loop,
            ok=False,
            duration_s=dur_s,
            sr=sr,
            channels=ch,
            peak=0.0,
            peak_db=-120.0,
            rms_db=-120.0,
            lufs=-120.0,
            crest_db=0.0,
            dc_offset=0.0,
            active_ratio=0.0,
            seam_diff=0.0,
            stereo_corr=None,
            lr_balance_db=None,
            bands_db={name: -80.0 for name, _, _ in BAND_EDGES},
            spectral_centroid_hz=0.0,
            spectral_rolloff85_hz=0.0,
            max_tonal_spike_db=0.0,
            max_tonal_spike_hz=0.0,
            temporal_rms_std_db=0.0,
            issues=["non_finite"],
            recommendations=["Check SC SynthDef for NaN/Inf (divide-by-zero, unstable Filter/Feedback)."],
        )

    data64 = data.astype(np.float64)
    mono = np.mean(data64, axis=1) if ch > 1 else data64[:, 0]
    peak = float(np.max(np.abs(data64)))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    rms = math.sqrt(float(np.mean(mono * mono)) + 1e-18)
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    lufs = measure_lufs(data64, sr)
    crest_db = peak_db - rms_db
    dc_offset = float(np.max(np.abs(np.mean(data64, axis=0))))

    b50 = _block_rms_db(mono, sr, 0.05)
    active_ratio = float(np.mean(b50 > -50.0))

    b100 = _block_rms_db(mono, sr, 0.10)
    active_b100 = b100[b100 > -55.0]
    temporal_std_db = float(np.std(active_b100)) if active_b100.size >= 2 else 0.0

    seam_diff = float(np.max(np.abs(data64[0] - data64[-1]))) if frames > 1 else 0.0

    stereo_corr: float | None = None
    lr_balance_db: float | None = None
    if ch >= 2:
        l_ch, r_ch = data64[:, 0], data64[:, 1]
        l_std, r_std = float(np.std(l_ch)), float(np.std(r_ch))
        if l_std > 1e-9 and r_std > 1e-9:
            stereo_corr = float(np.corrcoef(l_ch, r_ch)[0, 1])
        else:
            stereo_corr = 0.0
        l_rms = math.sqrt(float(np.mean(l_ch * l_ch)) + 1e-18)
        r_rms = math.sqrt(float(np.mean(r_ch * r_ch)) + 1e-18)
        lr_balance_db = 20.0 * math.log10(max(l_rms, 1e-9) / max(r_rms, 1e-9))

    bands_db, centroid_hz, rolloff85_hz, spike_db, spike_hz = _compute_spectral_metrics(mono, sr)

    if peak < 0.01 or rms_db < -55.0:
        issues.append("silent")
        recs.append("Signal is near-silent; verify SC Out.ar bus index, EnvGen level, and SynthDef gain.")
    if peak > 0.99:
        issues.append("clipping")
        recs.append(f"Output clips (peak={peak:.3f}); reduce SC master gain or add soft headroom before export.")
    if dc_offset > 0.02:
        issues.append("dc_offset")
        recs.append(f"DC offset is high ({dc_offset:.4f}); insert LeakDC.ar in SC or DC-block in Python mastering.")
    if expected_channels is not None and ch != expected_channels:
        issues.append("channel_mismatch")
        recs.append(f"Expected {expected_channels}ch but got {ch}ch; adjust SC numOutputBusChannels or --channels.")
    if is_loop and seam_diff > float(profile["max_seam"]):
        issues.append("loop_seam")
        recs.append(
            f"Loop seam jump {seam_diff:.4f} > {profile['max_seam']:.3f}; render warmup+loop+xfade tail in SC "
            "and increase Python --xfade-sec."
        )
    if not eff_allow_tonal and spike_db > float(profile["max_tonal_spike_db"]):
        issues.append("metallic_ringing")
        recs.append(
            f"Narrowband spike +{spike_db:.1f}dB @ {spike_hz:.0f}Hz; widen BPF/BRF rq (>=0.6), lower Ringz/Resonz "
            "decay, or replace with broadband/PinkNoise filtering (use --allow-tonal only for vocal/ui)."
        )
    if category == "ambient" and dur_s >= 2.0 and temporal_std_db < float(profile["min_temporal_std_db"]):
        issues.append("static_noise")
        recs.append(
            f"Ambient feels static (100ms RMS std={temporal_std_db:.2f}dB < {profile['min_temporal_std_db']:.2f}dB); "
            "add slow LFNoise2.kr amplitude/tilt drift and sparse event layers in SC."
        )

    if active_ratio < float(profile["min_active_ratio"]):
        warnings.append(f"low_activity({active_ratio:.2f}<{profile['min_active_ratio']:.2f})")
        recs.append("Large silent tail/head; tighten EnvGen duration or trim excess silence in SC.")
    if stereo_corr is not None and stereo_corr < -0.25:
        warnings.append(f"phase_inverted({stereo_corr:.2f})")
        recs.append("Stereo correlation is negative (risk of mono cancellation); check L/R polarity or delay taps.")
    if lr_balance_db is not None and abs(lr_balance_db) > 4.0:
        warnings.append(f"lr_imbalance({lr_balance_db:+.1f}dB)")
        recs.append("L/R balance skewed >4 dB; center bed panning or balance Pan2 offsets.")
    if abs(lufs - eff_target_lufs) > 12.0 and "silent" not in issues:
        warnings.append(f"raw_lufs_far({lufs:.1f} vs {eff_target_lufs:.1f})")

    ref_band_delta_db: dict[str, float] | None = None
    ref_centroid_ratio: float | None = None
    ref_crest_delta_db: float | None = None
    if ref_path:
        ref_data, ref_sr = read_audio(ref_path)
        ref_mono = np.mean(ref_data.astype(np.float64), axis=1) if ref_data.shape[1] > 1 else ref_data[:, 0].astype(np.float64)
        ref_peak = float(np.max(np.abs(ref_data)))
        ref_rms = math.sqrt(float(np.mean(ref_mono * ref_mono)) + 1e-18)
        ref_crest = 20.0 * math.log10(max(ref_peak, 1e-9)) - 20.0 * math.log10(max(ref_rms, 1e-9))
        ref_bands, ref_centroid, _, _, _ = _compute_spectral_metrics(ref_mono, ref_sr)
        ref_band_delta_db = {k: bands_db[k] - ref_bands[k] for k, _, _ in BAND_EDGES}
        ref_centroid_ratio = centroid_hz / max(ref_centroid, 1.0)
        ref_crest_delta_db = crest_db - ref_crest
        for k, delta in ref_band_delta_db.items():
            if abs(delta) > 9.0:
                direction = "cut" if delta > 0 else "boost"
                band_name = k.replace("_db", "")
                recs.append(
                    f"Reference mismatch in '{band_name}' band ({delta:+.1f}dB); {direction} that region in SC."
                )
        if abs(ref_crest_delta_db) > 6.0:
            hint = "more transient/less compressed" if ref_crest_delta_db > 0 else "denser/more punchy"
            recs.append(
                f"Crest factor differs from reference by {ref_crest_delta_db:+.1f}dB; adjust SC dynamics ({hint})."
            )

    return CritiqueReport(
        path=path,
        category=category,
        is_loop=is_loop,
        ok=len(issues) == 0,
        duration_s=dur_s,
        sr=sr,
        channels=ch,
        peak=peak,
        peak_db=peak_db,
        rms_db=rms_db,
        lufs=lufs,
        crest_db=crest_db,
        dc_offset=dc_offset,
        active_ratio=active_ratio,
        seam_diff=seam_diff,
        stereo_corr=stereo_corr,
        lr_balance_db=lr_balance_db,
        bands_db=bands_db,
        spectral_centroid_hz=centroid_hz,
        spectral_rolloff85_hz=rolloff85_hz,
        max_tonal_spike_db=spike_db,
        max_tonal_spike_hz=spike_hz,
        temporal_rms_std_db=temporal_std_db,
        issues=issues,
        warnings=warnings,
        recommendations=recs,
        ref_band_delta_db=ref_band_delta_db,
        ref_centroid_ratio=ref_centroid_ratio,
        ref_crest_delta_db=ref_crest_delta_db,
    )


def master_and_export(
    in_wav: str,
    out_path: str,
    category: str = "sfx",
    is_loop: bool = False,
    xfade_sec: float = 0.0,
    target_lufs: float | None = None,
    peak_db: float = -1.0,
    channels: int | None = None,
    space_wet: float = 0.0,
    space_dist: float = 12.0,
    ogg_quality: float = 0.75,
    ref_path: str | None = None,
    allow_tonal: bool | None = None,
) -> tuple[AudioStats, CritiqueReport]:
    """Stage 4: Loop-fold, spatialize, LUFS-master, encode, and re-verify final asset."""
    if category not in CATEGORY_PROFILES:
        raise ValueError(f"Unknown category '{category}'. Expected one of: {', '.join(CATEGORY_PROFILES)}")
    profile = CATEGORY_PROFILES[category]
    eff_lufs = float(profile["target_lufs"] if target_lufs is None else target_lufs)

    audio, sr = read_audio(in_wav)
    if channels is not None:
        audio = ensure_channels(audio, channels)
    if is_loop and xfade_sec > 0.0:
        audio = make_seamless_loop(audio, int(round(sr * xfade_sec)))
    if space_wet > 0.0:
        audio = outdoor_space(audio, sr=sr, dist_m=space_dist, wet=space_wet)
        if channels is not None:
            audio = ensure_channels(audio, channels)

    mastered = master_audio_lufs(
        audio,
        sr=sr,
        target_lufs=eff_lufs,
        peak_ceiling_db=peak_db,
        is_loop=is_loop,
    )
    write_audio(out_path, mastered, sr=sr, ogg_quality=ogg_quality)

    stats = validate_audio_file(out_path, is_loop=is_loop)
    report = critique_audio(
        out_path,
        category=category,
        is_loop=is_loop,
        expected_channels=channels,
        ref_path=ref_path,
        target_lufs=eff_lufs,
        allow_tonal=allow_tonal,
    )
    return stats, report


def _atomic_copy_file(src: str, dst: str) -> None:
    dst_dir = os.path.dirname(os.path.abspath(dst))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_copy_", dir=dst_dir or ".")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _resolve_cooker(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --cooker not found: {p}")
        return str(p)
    repo_root = Path(_ENGINE_ROOT)
    candidates = [
        repo_root / "target" / "release" / "forge_cli",
        repo_root / "target" / "debug" / "forge_cli",
        repo_root / "target" / "release" / "engine_cli",
        repo_root / "target" / "debug" / "engine_cli",
        repo_root.parent / "target" / "release" / "forge_cli",
        repo_root.parent / "target" / "debug" / "forge_cli",
        repo_root.parent / "target" / "release" / "engine_cli",
        repo_root.parent / "target" / "debug" / "engine_cli",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    for tool_name in ("forge_cli", "engine_cli"):
        found = shutil.which(tool_name)
        if found:
            return found
    raise FileNotFoundError(
        "forge_cli (or engine_cli) not found. Build it first with:\n"
        f"  cargo build --release --manifest-path {repo_root / 'Cargo.toml'} -p forge_cli"
    )


def run_bank_pipeline(
    spec_path: str,
    out_logical: str = "assets/audio",
    category_override: str | None = None,
    cooker: str | None = None,
    keep_work: bool = False,
    force: bool = False,
    timeout: int = 120,
) -> tuple[int, dict[str, Any]]:
    """Run SC NRT -> Critic -> Polish -> Rust cook-audio -> Final Audit -> Atomic Layer Commit."""
    abs_spec = Path(spec_path).resolve()
    if not abs_spec.is_file():
        return 1, {"stage": "load_spec", "error": f"Bank spec not found: {abs_spec}"}

    spec = json.loads(abs_spec.read_text(encoding="utf-8"))
    bank_id = spec["bank_id"]
    looping = bool(spec.get("looping", False))
    category = category_override or spec.get("category") or "sfx"
    allow_tonal = spec.get("allow_tonal")
    target_lufs = float(spec.get("target_lufs", CATEGORY_PROFILES.get(category, {}).get("target_lufs", -15.0)))
    peak_ceiling = float(spec.get("true_peak_ceiling_dbtp", -1.0))

    if _ENGINE_ROOT not in sys.path:
        sys.path.insert(0, _ENGINE_ROOT)
    from blender_addon_v2.asset_layer import LayerExportContext  # noqa: E402

    ctx = LayerExportContext.from_path(abs_spec)
    out_logical_clean = out_logical.replace("\\", "/").strip("/")
    dst_bank = ctx.export_path(f"{out_logical_clean}/{bank_id}.bank")
    dst_ogg = ctx.export_path(f"{out_logical_clean}/{bank_id}.ogg")

    work_dir = tempfile.mkdtemp(prefix=f"ubx_bank_{bank_id}_")
    try:
        base_dir = abs_spec.parent
        layer_reports: list[dict[str, Any]] = []
        rewritten_layers: list[dict[str, Any]] = []
        raw_failed = False

        for idx, layer in enumerate(spec.get("layers", [])):
            kind = layer["kind"]
            src_abs = (base_dir / layer["source_path"]).resolve()
            if kind == "super_collider_nrt":
                raw_wav = os.path.join(work_dir, f"{idx}_raw.wav")
                ren = run_sc_nrt(str(src_abs), raw_wav, params=layer.get("params"), timeout=timeout)
                if not ren.ok:
                    return 1, {
                        "stage": "render",
                        "bank_id": bank_id,
                        "layer_index": idx,
                        "render": ren.to_dict(),
                    }
                crit = critique_audio(
                    raw_wav,
                    category=category,
                    is_loop=False,
                    target_lufs=target_lufs,
                    allow_tonal=allow_tonal,
                )
                layer_reports.append(
                    {"layer_index": idx, "kind": kind, "source": str(src_abs), "render": ren.to_dict(), "critique": crit.to_dict()}
                )
                if not crit.ok:
                    raw_failed = True
                    continue

                polished_wav = os.path.join(work_dir, f"{idx}_polished.wav")
                raw_audio, raw_sr = read_audio(raw_wav)
                polished = polish_audio(
                    raw_audio,
                    sr=raw_sr,
                    is_loop=looping,
                    xfade_sec=float(layer.get("xfade_sec", spec.get("xfade_sec", 0.0))),
                    space_wet=float(layer.get("space_wet", spec.get("space_wet", 0.0))),
                    space_dist=float(layer.get("space_dist", spec.get("space_dist", 12.0))),
                    peak_ceiling_db=peak_ceiling,
                )
                write_audio(polished_wav, polished, sr=raw_sr, wav_float=True)

                rewritten = {
                    k: v for k, v in layer.items() if k not in ("params", "xfade_sec", "space_wet", "space_dist")
                }
                rewritten["kind"] = "transient_foley"
                rewritten["source_path"] = polished_wav
                rewritten_layers.append(rewritten)
            elif kind == "transient_foley":
                if not src_abs.is_file():
                    return 1, {
                        "stage": "foley_missing",
                        "bank_id": bank_id,
                        "layer_index": idx,
                        "error": f"Foley layer not found: {src_abs}",
                    }
                crit = critique_audio(
                    str(src_abs),
                    category=category,
                    is_loop=False,
                    target_lufs=target_lufs,
                    allow_tonal=allow_tonal,
                )
                layer_reports.append(
                    {"layer_index": idx, "kind": kind, "source": str(src_abs), "warning_only": True, "critique": crit.to_dict()}
                )
                rewritten = {k: v for k, v in layer.items() if k not in ("xfade_sec", "space_wet", "space_dist")}
                rewritten["source_path"] = str(src_abs)
                rewritten_layers.append(rewritten)
            else:
                return 1, {"stage": "invalid_layer", "error": f"Unknown layer kind '{kind}'"}

        if raw_failed and not force:
            return 2, {
                "stage": "critique_raw",
                "bank_id": bank_id,
                "category": category,
                "layers": layer_reports,
            }

        cooker_bin = _resolve_cooker(cooker)
        work_spec_path = os.path.join(work_dir, "spec.json")
        cooked_spec = {
            "bank_id": bank_id,
            "looping": looping,
            "target_lufs": target_lufs,
            "true_peak_ceiling_dbtp": peak_ceiling,
            "category": category,
            "layers": rewritten_layers,
        }
        with open(work_spec_path, "w", encoding="utf-8") as fh:
            json.dump(cooked_spec, fh, indent=2)

        proc = subprocess.run(
            [cooker_bin, "cook-audio", "--bank-spec", work_spec_path, "--out-dir", out_logical_clean],
            cwd=work_dir,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return 1, {
                "stage": "cook_audio",
                "bank_id": bank_id,
                "returncode": proc.returncode,
                "stderr": _tail_lines(proc.stderr),
                "stdout": _tail_lines(proc.stdout),
            }

        work_ogg = os.path.join(work_dir, out_logical_clean, f"{bank_id}.ogg")
        work_bank = os.path.join(work_dir, out_logical_clean, f"{bank_id}.bank")
        stats = validate_audio_file(work_ogg, is_loop=looping)
        final_crit = critique_audio(
            work_ogg,
            category=category,
            is_loop=looping,
            target_lufs=target_lufs,
            allow_tonal=allow_tonal,
        )
        if not stats.ok or not final_crit.ok:
            return 3, {
                "stage": "final_audit_failed",
                "bank_id": bank_id,
                "category": category,
                "layers": layer_reports,
                "validate": dataclasses.asdict(stats),
                "final_critique": final_crit.to_dict(),
            }

        _atomic_copy_file(work_ogg, dst_ogg)
        _atomic_copy_file(work_bank, dst_bank)
        cook_report = json.loads(Path(work_bank).read_text(encoding="utf-8"))

        return 0, {
            "stage": "complete",
            "bank_id": bank_id,
            "layer_id": ctx.layer.layer_id,
            "category": category,
            "looping": looping,
            "out_bank": dst_bank,
            "out_ogg": dst_ogg,
            "layers": layer_reports,
            "validate": dataclasses.asdict(stats),
            "final_critique": final_crit.to_dict(),
            "cook_after": cook_report.get("after", {}),
        }
    finally:
        if not keep_work:
            shutil.rmtree(work_dir, ignore_errors=True)


def _run_self_test() -> int:
    """Exercise negative (metallic ringing caught) and positive (full loop + OGG) SC NRT paths."""
    bad_scd = r"""(
var outPath = "SC_OUT_WAV".getenv;
var paramsPath = "SC_PARAMS_JSON".getenv;
var params, raw, ringFreq, dur, sr, def, score;

dur = 3.0;
sr = 44100;
ringFreq = 2600.0;
if(paramsPath.notNil) {
    raw = File.readAllString(paramsPath);
    params = raw.parseYAML;
    if(params["ring_freq"].notNil) { ringFreq = params["ring_freq"].asFloat; };
};

def = SynthDef(\ubxBadRingTest, { |out=0, freq=2600|
    var exc = PinkNoise.ar(0.08);
    var ring = Ringz.ar(Impulse.ar(4), freq, 0.8) * 0.65;
    Out.ar(out, [exc + ring, exc + ring]);
});

score = Score([
    [0.0, [\d_recv, def.asBytes]],
    [0.0, [\s_new, \ubxBadRingTest, 1000, 0, 0, \freq, ringFreq]],
    [dur, [\c_set, 0, 0]]
]);

score.recordNRT(
    oscFilePath: outPath ++ ".osc",
    outputFilePath: outPath,
    headerFormat: "WAV",
    sampleFormat: "float",
    options: ServerOptions.new.numOutputBusChannels_(2).sampleRate_(sr),
    duration: dur,
    action: {
        if(File.exists(outPath ++ ".osc")) { File.delete(outPath ++ ".osc"); };
        0.exit;
    }
);
)
"""

    good_scd = r"""(
var outPath = "SC_OUT_WAV".getenv;
var paramsPath = "SC_PARAMS_JSON".getenv;
var params, raw, gain, lpfHz, dur, xfade, totalDur, sr, def, score;

sr = 44100;
dur = 3.0;
xfade = 0.6;
gain = 0.25;
lpfHz = 1400.0;
if(paramsPath.notNil) {
    raw = File.readAllString(paramsPath);
    params = raw.parseYAML;
    if(params["gain"].notNil) { gain = params["gain"].asFloat; };
    if(params["lpf_hz"].notNil) { lpfHz = params["lpf_hz"].asFloat; };
};
totalDur = dur + xfade;

def = SynthDef(\ubxGoodAmbientTest, { |out=0, g=0.25, cutoff=1400|
    var driftL, driftR, bedL, bedR;
    RandSeed.ir(1, 4242);
    driftL = LFNoise2.kr(0.75).range(0.55, 1.25);
    driftR = LFNoise2.kr(0.68).range(0.55, 1.25);
    bedL = LPF.ar(HPF.ar(PinkNoise.ar(g), 60), cutoff) * driftL
         + LPF.ar(HPF.ar(BrownNoise.ar(g * 0.8), 40), 220) * LFNoise2.kr(0.5).range(0.6, 1.2);
    bedR = LPF.ar(HPF.ar(PinkNoise.ar(g), 60), cutoff) * driftR
         + LPF.ar(HPF.ar(BrownNoise.ar(g * 0.8), 40), 220) * LFNoise2.kr(0.45).range(0.6, 1.2);
    Out.ar(out, LeakDC.ar([bedL, bedR]));
});

score = Score([
    [0.0, [\d_recv, def.asBytes]],
    [0.0, [\s_new, \ubxGoodAmbientTest, 1000, 0, 0, \g, gain, \cutoff, lpfHz]],
    [totalDur, [\c_set, 0, 0]]
]);

score.recordNRT(
    oscFilePath: outPath ++ ".osc",
    outputFilePath: outPath,
    headerFormat: "WAV",
    sampleFormat: "float",
    options: ServerOptions.new.numOutputBusChannels_(2).sampleRate_(sr),
    duration: totalDur,
    action: {
        if(File.exists(outPath ++ ".osc")) { File.delete(outPath ++ ".osc"); };
        0.exit;
    }
);
)
"""

    with tempfile.TemporaryDirectory(prefix="ubx_sc_selftest_") as td:
        bad_scd_path = os.path.join(td, "bad.scd")
        good_scd_path = os.path.join(td, "good.scd")
        bad_wav = os.path.join(td, "bad_raw.wav")
        good_wav = os.path.join(td, "good_raw.wav")
        good_ogg = os.path.join(td, "good_final.ogg")
        with open(bad_scd_path, "w", encoding="utf-8") as fh:
            fh.write(bad_scd)
        with open(good_scd_path, "w", encoding="utf-8") as fh:
            fh.write(good_scd)

        print("==> [self-test 1/2] Negative case: SC ringing defect must fail critic")
        res_bad = run_sc_nrt(bad_scd_path, bad_wav, params={"ring_freq": 2800.0}, timeout=60)
        if not res_bad.ok:
            print("FAIL: bad SC render failed unexpectedly:", res_bad.errors, file=sys.stderr)
            print(res_bad.log_tail, file=sys.stderr)
            return 1
        rep_bad = critique_audio(bad_wav, category="ambient", is_loop=False)
        print(rep_bad.format_text())
        if rep_bad.ok or "metallic_ringing" not in rep_bad.issues:
            print("FAIL: critic did not catch metallic_ringing on defective SC render!", file=sys.stderr)
            return 1

        print("==> [self-test 2/2] Positive case: revised SC -> critic pass -> LUFS loop OGG -> final audit")
        res_good = run_sc_nrt(good_scd_path, good_wav, params={"gain": 0.28, "lpf_hz": 1200.0}, timeout=60)
        if not res_good.ok:
            print("FAIL: good SC render failed unexpectedly:", res_good.errors, file=sys.stderr)
            print(res_good.log_tail, file=sys.stderr)
            return 1
        rep_raw = critique_audio(good_wav, category="ambient", is_loop=False)
        print(rep_raw.format_text())
        if not rep_raw.ok:
            print("FAIL: revised SC raw render failed critic:", rep_raw.issues, file=sys.stderr)
            return 1

        stats, rep_final = master_and_export(
            good_wav,
            good_ogg,
            category="ambient",
            is_loop=True,
            xfade_sec=0.6,
            channels=2,
        )
        print(rep_final.format_text())
        if not stats.ok or not rep_final.ok:
            print(
                f"FAIL: final audit failed (stats={stats.issues}, critic={rep_final.issues})",
                file=sys.stderr,
            )
            return 1

    print("SELF-TEST PASSED: SC NRT -> Critic (reject defect) -> Revised SC -> LUFS Loop OGG -> Final Audit OK.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ubuntunux-engine SuperCollider NRT -> Python Acoustic Critic -> Polish/Cook -> Audit pipeline."
    )
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end negative & positive SC NRT checks.")
    sub = parser.add_subparsers(dest="command")

    p_ren = sub.add_parser("render", help="Stage 1: Render a SuperCollider .scd script to 32-bit float WAV.")
    p_ren.add_argument("--scd", required=True)
    p_ren.add_argument("--out-wav", required=True)
    p_ren.add_argument("--params", default=None, help="Optional JSON parameter file path.")
    p_ren.add_argument("--timeout", type=int, default=120)

    p_cri = sub.add_parser("critique", help="Stage 2: Analyze an audio file and emit SC revision guidance.")
    p_cri.add_argument("audio_path")
    p_cri.add_argument("--category", choices=sorted(CATEGORY_PROFILES), default="sfx")
    p_cri.add_argument("--loop", action="store_true")
    p_cri.add_argument("--channels", type=int, default=None)
    p_cri.add_argument("--ref", default=None, help="Optional reference recording (.wav/.ogg) for spectral comparison.")
    p_cri.add_argument("--target-lufs", type=float, default=None)
    p_cri.add_argument("--allow-tonal", action="store_true", default=None)
    p_cri.add_argument("--json", action="store_true")

    p_mas = sub.add_parser("master", help="Stage 4: Loop-fold, spatialize, LUFS-master, encode, and verify.")
    p_mas.add_argument("--in-wav", required=True)
    p_mas.add_argument("--out", required=True)
    p_mas.add_argument("--category", choices=sorted(CATEGORY_PROFILES), default="sfx")
    p_mas.add_argument("--loop", action="store_true")
    p_mas.add_argument("--xfade-sec", type=float, default=0.0)
    p_mas.add_argument("--target-lufs", type=float, default=None)
    p_mas.add_argument("--peak-db", type=float, default=-1.0)
    p_mas.add_argument("--channels", type=int, default=None)
    p_mas.add_argument("--space-wet", type=float, default=0.0)
    p_mas.add_argument("--space-dist", type=float, default=12.0)
    p_mas.add_argument("--ogg-quality", type=float, default=0.75)
    p_mas.add_argument("--ref", default=None)
    p_mas.add_argument("--allow-tonal", action="store_true", default=None)
    p_mas.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run", help="Stages 1 -> 2 -> 4 (exits 2 if raw SC render fails critic).")
    p_run.add_argument("--scd", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--category", choices=sorted(CATEGORY_PROFILES), default="sfx")
    p_run.add_argument("--params", default=None)
    p_run.add_argument("--timeout", type=int, default=120)
    p_run.add_argument("--loop", action="store_true")
    p_run.add_argument("--xfade-sec", type=float, default=0.0)
    p_run.add_argument("--target-lufs", type=float, default=None)
    p_run.add_argument("--peak-db", type=float, default=-1.0)
    p_run.add_argument("--channels", type=int, default=None)
    p_run.add_argument("--space-wet", type=float, default=0.0)
    p_run.add_argument("--space-dist", type=float, default=12.0)
    p_run.add_argument("--ogg-quality", type=float, default=0.75)
    p_run.add_argument("--ref", default=None)
    p_run.add_argument("--allow-tonal", action="store_true", default=None)
    p_run.add_argument("--keep-raw-wav", default=None)
    p_run.add_argument("--force-master", action="store_true")
    p_run.add_argument("--json", action="store_true")

    p_bank = sub.add_parser("bank", help="Hybrid .bank pipeline: SC NRT -> Critic -> Polish -> Rust cook-audio -> Audit.")
    p_bank.add_argument("--spec", required=True, help="Path to <bank_id>.bank.json spec.")
    p_bank.add_argument("--out-logical", default="assets/audio", help="Target logical directory inside owning layer.")
    p_bank.add_argument("--category", choices=sorted(CATEGORY_PROFILES), default=None)
    p_bank.add_argument("--cooker", default=None, help="Optional explicit path to engine_cli.")
    p_bank.add_argument("--timeout", type=int, default=120)
    p_bank.add_argument("--keep-work", action="store_true")
    p_bank.add_argument("--force", action="store_true", help="Proceed past Stage 2 critique failures.")
    p_bank.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if args.command == "render":
        res = run_sc_nrt(args.scd, args.out_wav, params=args.params, timeout=args.timeout)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1

    if args.command == "critique":
        rep = critique_audio(
            args.audio_path,
            category=args.category,
            is_loop=args.loop,
            expected_channels=args.channels,
            ref_path=args.ref,
            target_lufs=args.target_lufs,
            allow_tonal=args.allow_tonal,
        )
        print(json.dumps(rep.to_dict(), indent=2) if args.json else rep.format_text())
        return 0 if rep.ok else 2

    if args.command == "master":
        stats, rep = master_and_export(
            args.in_wav,
            args.out,
            category=args.category,
            is_loop=args.loop,
            xfade_sec=args.xfade_sec,
            target_lufs=args.target_lufs,
            peak_db=args.peak_db,
            channels=args.channels,
            space_wet=args.space_wet,
            space_dist=args.space_dist,
            ogg_quality=args.ogg_quality,
            ref_path=args.ref,
            allow_tonal=args.allow_tonal,
        )
        payload = {"validate": dataclasses.asdict(stats), "critique": rep.to_dict()}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(rep.format_text())
            if not stats.ok:
                print(f"  validate_issues: {', '.join(stats.issues)}")
        return 0 if (stats.ok and rep.ok) else 1

    if args.command == "run":
        with tempfile.TemporaryDirectory(prefix="ubx_sc_run_") as td:
            raw_wav = os.path.abspath(args.keep_raw_wav) if args.keep_raw_wav else os.path.join(td, "raw.wav")
            res = run_sc_nrt(args.scd, raw_wav, params=args.params, timeout=args.timeout)
            if not res.ok:
                if args.json:
                    print(json.dumps({"stage": "render", "render": res.to_dict()}, indent=2))
                else:
                    print(f"[FAIL] Stage 1 SC render failed: {'; '.join(res.errors)}", file=sys.stderr)
                    if res.log_tail:
                        print(res.log_tail, file=sys.stderr)
                return 1

            raw_rep = critique_audio(
                raw_wav,
                category=args.category,
                is_loop=False,
                expected_channels=args.channels,
                ref_path=args.ref,
                target_lufs=args.target_lufs,
                allow_tonal=args.allow_tonal,
            )
            if not raw_rep.ok and not args.force_master:
                if args.json:
                    print(json.dumps({"stage": "critique_raw", "render": res.to_dict(), "raw_critique": raw_rep.to_dict()}, indent=2))
                else:
                    print("Stage 2 raw SC critique FAILED (revise .scd/params and re-run):")
                    print(raw_rep.format_text())
                return 2

            stats, final_rep = master_and_export(
                raw_wav,
                args.out,
                category=args.category,
                is_loop=args.loop,
                xfade_sec=args.xfade_sec,
                target_lufs=args.target_lufs,
                peak_db=args.peak_db,
                channels=args.channels,
                space_wet=args.space_wet,
                space_dist=args.space_dist,
                ogg_quality=args.ogg_quality,
                ref_path=args.ref,
                allow_tonal=args.allow_tonal,
            )
            ok = stats.ok and final_rep.ok
            if args.json:
                print(
                    json.dumps(
                        {
                            "stage": "complete" if ok else "final_audit_failed",
                            "render": res.to_dict(),
                            "raw_critique": raw_rep.to_dict(),
                            "validate": dataclasses.asdict(stats),
                            "final_critique": final_rep.to_dict(),
                        },
                        indent=2,
                    )
                )
            else:
                print("=== Stage 2: Raw SC Critique ===")
                print(raw_rep.format_text())
                print("=== Stage 4: Final Export Audit ===")
                print(final_rep.format_text())
                if not stats.ok:
                    print(f"  validate_issues: {', '.join(stats.issues)}")
            return 0 if ok else 1

    if args.command == "bank":
        code, payload = run_bank_pipeline(
            args.spec,
            out_logical=args.out_logical,
            category_override=args.category,
            cooker=args.cooker,
            keep_work=args.keep_work,
            force=args.force,
            timeout=args.timeout,
        )
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            stage = payload.get("stage", "unknown")
            print(f"[bank:{payload.get('bank_id', '?')}] stage={stage} (exit={code})")
            for lr in payload.get("layers", []):
                crit = lr.get("critique", {})
                status = "PASS" if crit.get("ok") else ("WARN" if lr.get("warning_only") else "FAIL")
                print(f"  layer[{lr['layer_index']}] {lr['kind']}: {status} issues={crit.get('issues', [])}")
                for rec in crit.get("recommendations", []):
                    print(f"    - {rec}")
            if "final_critique" in payload:
                fc = payload["final_critique"]
                print(
                    f"  final: ok={fc.get('ok')} lufs={fc.get('lufs', 0):.2f} "
                    f"peak_db={fc.get('peak_db', 0):.2f} issues={fc.get('issues', [])}"
                )
            if "error" in payload:
                print(f"  error: {payload['error']}", file=sys.stderr)
        return code

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
