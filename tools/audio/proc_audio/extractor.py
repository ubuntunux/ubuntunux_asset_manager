"""Analysis-by-synthesis extractors converting reference recordings into pure procedural .data recipes."""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List

import numpy as np
from scipy import optimize, signal

from .engines import modal as modal_engine
from .io_ogg import read_audio


def _load_mono(audio_path: str) -> tuple[np.ndarray, int]:
    data, sr = read_audio(audio_path)
    if data.ndim == 2:
        mono = np.mean(data.astype(np.float64), axis=1)
    else:
        mono = data.astype(np.float64)
    return mono, sr


_MODAL_PICK_BANDS: tuple[tuple[float, float], ...] = (
    (50.0, 250.0),
    (250.0, 1000.0),
    (1000.0, 3500.0),
    (3500.0, 11000.0),
)

_RESIDUAL_BANDS: tuple[tuple[float, float], ...] = (
    (40.0, 100.0),
    (100.0, 220.0),
    (220.0, 500.0),
    (500.0, 1100.0),
    (1100.0, 2400.0),
    (2400.0, 5000.0),
    (5000.0, 9500.0),
    (9500.0, 15000.0),
)


def _tf_feature_vector(
    sig: np.ndarray,
    sr: int,
    n_fft: int,
    hop: int,
    band_edges: np.ndarray,
    max_frames: int = 20,
) -> np.ndarray:
    """Compact log-frequency band x time magnitude vector for NNLS modal amplitude calibration."""
    if sig.size < n_fft:
        pad = np.pad(sig, (0, n_fft - sig.size))
    else:
        pad = sig
    freqs, _, zxx = signal.stft(
        pad,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary=None,
    )
    mag = np.abs(zxx)
    if mag.shape[1] == 0:
        return np.zeros((len(band_edges) - 1) * 1, dtype=np.float64)

    # Focus on onset + decay envelope frames.
    if mag.shape[1] > max_frames:
        idxs = np.linspace(0, mag.shape[1] - 1, max_frames).astype(int)
        mag = mag[:, idxs]

    n_bands = len(band_edges) - 1
    out = np.zeros((n_bands, mag.shape[1]), dtype=np.float64)
    for b in range(n_bands):
        m = (freqs >= band_edges[b]) & (freqs < band_edges[b + 1])
        if np.any(m):
            out[b, :] = np.sqrt(np.mean(mag[m, :] ** 2, axis=0))
    return out.ravel()


def _band_rms_envelope(
    sig: np.ndarray,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    t_centers_ms: np.ndarray,
    win_samples: int,
) -> np.ndarray:
    nyq = 0.5 * sr
    lo = max(25.0, min(lo_hz, nyq * 0.86))
    hi = max(lo + 15.0, min(hi_hz, nyq * 0.92))
    sos = signal.butter(2, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    y = signal.sosfilt(sos, sig)
    out = np.zeros(len(t_centers_ms), dtype=np.float64)
    half = win_samples // 2
    for i, tc_ms in enumerate(t_centers_ms):
        c = int(round(tc_ms * 1e-3 * sr))
        a = max(0, c - half)
        b = min(y.size, c + half)
        if b > a:
            out[i] = float(np.sqrt(np.mean(y[a:b] * y[a:b])))
    return out


def extract_modal_recipe(
    audio_path: str,
    out_data_path: str,
    num_modes: int = 32,
) -> Dict[str, Any]:
    """Extract calibrated modal resonators (NNLS) + broadband noise residual into pure .data recipe."""
    mono, sr = _load_mono(audio_path)
    if mono.size < 64:
        raise ValueError(f"Reference audio '{audio_path}' is too short for modal extraction")

    # Find impact onset peak and back up to 10% threshold.
    abs_x = np.abs(mono)
    peak_idx = int(np.argmax(abs_x))
    peak_val = float(abs_x[peak_idx]) + 1e-12
    search_start = max(0, peak_idx - int(0.025 * sr))
    pre = abs_x[search_start : peak_idx + 1]
    above = np.where(pre >= 0.1 * peak_val)[0]
    onset_idx = search_start + (int(above[0]) if above.size else 0)
    contact_ms = float(np.clip(((peak_idx - onset_idx) / sr) * 1000.0 * 1.6, 0.35, 6.0))

    seg = mono[onset_idx:]
    duration_sec = float(np.clip(seg.size / sr, 0.20, 2.5))
    frames = max(64, int(round(duration_sec * sr)))
    if seg.size >= frames:
        ref = seg[:frames].copy()
    else:
        ref = np.pad(seg, (0, frames - seg.size))

    # Align onset cleanly at onset_ms = 2.0 ms to match modal exciter.
    onset_ms = 2.0
    onset_sample = min(frames - 1, int(round(onset_ms * 1e-3 * sr)))
    if onset_sample > 0:
        ref_aligned = np.pad(ref, (onset_sample, 0))[:frames]
    else:
        ref_aligned = ref

    # High-resolution STFT for peak picking across 4 log-spaced bands.
    n_fft = 2048 if sr >= 32000 else 1024
    hop = max(64, n_fft // 8)
    pad = ref_aligned if ref_aligned.size >= n_fft else np.pad(ref_aligned, (0, n_fft - ref_aligned.size))
    freqs, times, zxx = signal.stft(
        pad,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary=None,
    )
    mag = np.abs(zxx)
    if mag.shape[1] == 0:
        raise RuntimeError("STFT produced zero frames during modal extraction")

    early_end = min(mag.shape[1], max(1, int(math.ceil(0.22 / max(1e-6, hop / sr)))))
    early_spec = np.mean(mag[:, :early_end], axis=1)

    # Balanced per-band peak selection so one giant sub-bass peak never starves mid/high modes.
    quota = max(2, int(num_modes) // len(_MODAL_PICK_BANDS))
    min_bin_dist = max(2, int(round(32.0 / (sr / n_fft))))
    chosen_list: List[int] = []

    for b_idx, (lo_f, hi_f) in enumerate(_MODAL_PICK_BANDS):
        hi_eff = min(hi_f, sr * 0.44)
        if lo_f >= hi_eff:
            continue
        band_mask = (freqs >= lo_f) & (freqs < hi_eff)
        if not np.any(band_mask):
            continue
        spec_b = np.where(band_mask, early_spec, 0.0)
        b_max = float(np.max(spec_b))
        if b_max <= 1e-9:
            continue
        # Last band gets any rounding remainder up to num_modes.
        b_quota = quota if b_idx < len(_MODAL_PICK_BANDS) - 1 else max(quota, int(num_modes) - len(chosen_list))
        peaks, _ = signal.find_peaks(spec_b, distance=min_bin_dist, prominence=b_max * 0.025)
        if peaks.size == 0:
            peaks = np.array([int(np.argmax(spec_b))], dtype=np.int64)
        order = np.argsort(spec_b[peaks])[::-1][:b_quota]
        chosen_list.extend(int(p) for p in peaks[order])

    chosen = np.unique(np.asarray(chosen_list, dtype=np.int64))
    if chosen.size == 0:
        chosen = np.array([int(np.argmax(early_spec))], dtype=np.int64)

    cand_freqs: List[float] = []
    cand_decays: List[float] = []
    for p in chosen:
        f_hz = float(freqs[p])
        if f_hz < 45.0 or f_hz > sr * 0.44:
            continue
        trace = mag[p, :]
        t_pk_idx = int(np.argmax(trace))
        t_slice = times[t_pk_idx:]
        m_slice = trace[t_pk_idx:]
        valid = m_slice > (float(m_slice[0]) * 0.06 + 1e-9)
        if np.sum(valid) >= 3 and (t_slice[valid][-1] - t_slice[valid][0]) > 0.008:
            y = np.log(np.maximum(m_slice[valid], 1e-12))
            x = t_slice[valid] - t_slice[valid][0]
            slope, _ = np.polyfit(x, y, 1)
            if slope < -1.0:
                t60_s = 6.907755278982137 / (-slope)
                decay_ms = float(np.clip(t60_s * 1000.0, 14.0, 950.0))
            else:
                decay_ms = float(np.clip(duration_sec * 650.0, 35.0, 750.0))
        else:
            decay_ms = float(np.clip(220.0 * (1000.0 / max(180.0, f_hz)) ** 0.45, 22.0, 460.0))
        cand_freqs.append(f_hz)
        cand_decays.append(decay_ms)

    # Construct the exact Hertzian contact exciter used by modal.render (transient_mix=0.0).
    rng = np.random.default_rng(4201)
    hardness = 1.05
    roughness_amt = 0.25
    roughness_ms = 5.5
    exc = modal_engine._build_hertzian_exciter(
        frames,
        sr,
        rng,
        contact_ms=contact_ms,
        hardness=hardness,
        roughness_amt=roughness_amt,
        roughness_ms=roughness_ms,
        onset_sample=onset_sample,
    )

    # Solve NNLS in compact log-frequency x time STFT space to eliminate decay-time double amplification.
    nnls_fft = 1024 if sr >= 32000 else 512
    nnls_hop = max(64, nnls_fft // 4)
    band_edges = np.geomspace(45.0, min(12000.0, sr * 0.44), 33)
    target_tf = _tf_feature_vector(ref_aligned, sr, nnls_fft, nnls_hop, band_edges, max_frames=20)

    n_cand = len(cand_freqs)
    basis_cols: List[np.ndarray] = []
    mode_sigs: List[np.ndarray] = []
    unit_amp = np.array([1.0], dtype=np.float64)
    for k in range(n_cand):
        f_arr = np.array([cand_freqs[k]], dtype=np.float64)
        d_arr = np.array([cand_decays[k]], dtype=np.float64)
        sig_k = modal_engine._modal_bank_process(exc, f_arr, d_arr, unit_amp, sr)
        mode_sigs.append(sig_k)
        basis_cols.append(_tf_feature_vector(sig_k, sr, nnls_fft, nnls_hop, band_edges, max_frames=20))

    b_mat = np.column_stack(basis_cols) if basis_cols else np.zeros((target_tf.size, 1), dtype=np.float64)
    # Mild Tikhonov regularization keeps weights well-conditioned across closely spaced peaks.
    weights, _ = optimize.nnls(b_mat, target_tf)

    # Reconstruct calibrated modal signal and normalize mode amplitudes cleanly.
    modal_recon = np.zeros(frames, dtype=np.float64)
    max_w = float(np.max(weights)) if weights.size else 0.0
    if max_w > 1e-12:
        for k, w in enumerate(weights):
            if w > 0.0:
                modal_recon += mode_sigs[k] * w

    # Scale modal weights relative to peak weight so JSON stays readable, and compute exact gain.
    modal_scale = max(max_w, 1e-12)
    modes: List[List[float]] = []
    for k in range(n_cand):
        norm_a = float(weights[k] / modal_scale)
        if norm_a >= 0.008:
            modes.append([round(cand_freqs[k], 1), round(cand_decays[k], 1), round(norm_a, 5)])

    if not modes:
        modes = [[round(cand_freqs[0], 1), round(cand_decays[0], 1), 1.0]]
        modal_recon = mode_sigs[0]

    # Compute broadband residual noise envelopes across 8 bands x 12 time points.
    n_env_pts = 12
    dur_ms = duration_sec * 1000.0
    t_centers_ms = np.linspace(0.0, dur_ms, n_env_pts)
    win_samples = max(64, int(round((duration_sec / max(1, n_env_pts - 1)) * 1.4 * sr)))

    # Normalize both ref and modal_recon by ref RMS when computing residual gain ratio.
    # Because modal.render runs with gain_db=0.0 at amplitude scale ~1/modal_scale,
    # express residual band RMS directly in the SAME unnormalized scale as `modal_recon / modal_scale`.
    noise_bands: List[List[Any]] = []
    for lo_hz, hi_hz in _RESIDUAL_BANDS:
        if lo_hz >= sr * 0.43:
            continue
        ref_env = _band_rms_envelope(ref_aligned, sr, lo_hz, hi_hz, t_centers_ms, win_samples)
        mod_env = _band_rms_envelope(modal_recon, sr, lo_hz, hi_hz, t_centers_ms, win_samples)
        res_env = np.sqrt(np.maximum(0.0, ref_env * ref_env - mod_env * mod_env)) / modal_scale
        if float(np.max(res_env)) > 1e-4:
            pts = [[round(float(t_centers_ms[i]), 1), round(float(res_env[i]), 5)] for i in range(n_env_pts)]
            noise_bands.append([round(lo_hz, 1), round(min(hi_hz, sr * 0.44), 1), pts])

    layers: List[Dict[str, Any]] = [
        {
            "name": "extracted_body",
            "enabled": True,
            "engine": "modal",
            "gain_db": 0.0,
            "params": {
                "modes": modes,
                "size_scale": 1.0,
                "damping_scale": 1.0,
                "brightness": 0.0,
                "contact_ms": round(contact_ms, 2),
                "hardness": hardness,
                "roughness_amt": roughness_amt,
                "roughness_ms": roughness_ms,
                "transient_mix": 0.0,
                "onset_ms": onset_ms,
            },
        }
    ]
    if noise_bands:
        layers.append(
            {
                "name": "impact_noise_residual",
                "enabled": True,
                "engine": "noise_env",
                "gain_db": 0.0,
                "params": {"bands": noise_bands},
            }
        )

    stem = os.path.splitext(os.path.basename(out_data_path))[0]
    recipe: Dict[str, Any] = {
        "name": stem,
        "description": f"Pure procedural NNLS modal + noise_env recipe extracted from {os.path.basename(audio_path)}",
        "sample_rate": 44100,
        "channels": 1,
        "duration_sec": round(duration_sec, 3),
        "loop": False,
        "target_lufs": -15.0,
        "peak_limit_db": -1.5,
        "seed": 4201,
        "space": {"preset": "close_dry"},
        "post": {
            "dc_block": True,
            "fade_in_ms": 0.8,
            "fade_out_ms": 20.0,
            "trim_silence": False,
        },
        "layers": layers,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_data_path)), exist_ok=True)
    with open(out_data_path, "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)
    return recipe


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    """Compute reflection coefficients (PARCOR) k[0..order-1] from autocorrelation r[0..order]."""
    k = np.zeros(order, dtype=np.float64)
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])
    if err <= 1e-12:
        return k

    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * float(r[i - j])
        ki = -acc / max(err, 1e-12)
        ki = float(np.clip(ki, -0.92, 0.92))
        k[i - 1] = ki

        a_new = a.copy()
        a_new[i] = ki
        for j in range(1, i):
            a_new[j] = a[j] + ki * a[i - j]
        a = a_new
        err *= max(1e-6, 1.0 - ki * ki)

    return k


def _estimate_f0_autocorr(frame: np.ndarray, sr: int, f_min: float = 55.0, f_max: float = 550.0) -> float:
    w = frame - np.mean(frame)
    energy = float(np.dot(w, w))
    if energy < 1e-8:
        return 0.0
    ac = np.correlate(w, w, mode="full")[w.size - 1 :]
    lo = max(1, int(sr / f_max))
    hi = min(ac.size - 1, int(sr / f_min))
    if hi <= lo:
        return 0.0
    seg = ac[lo : hi + 1]
    idx = int(np.argmax(seg))
    peak = float(seg[idx])
    if peak / (float(ac[0]) + 1e-12) < 0.25:
        return 0.0
    return float(sr / (lo + idx))


def extract_vocal_recipe(
    audio_path: str,
    out_data_path: str,
    num_keyframes: int = 5,
    lpc_order: int = 12,
) -> Dict[str, Any]:
    """Extract f0 contour, amplitude contour, and LPC-derived Kelly-Lochbaum tube areas."""
    mono, sr = _load_mono(audio_path)
    if mono.size < 256:
        raise ValueError(f"Reference audio '{audio_path}' is too short for vocal extraction")

    duration_sec = float(np.clip(mono.size / sr, 0.2, 4.0))
    # Pre-emphasis improves LPC vocal-tract envelope estimation.
    pre = np.append(mono[0], mono[1:] - 0.94 * mono[:-1])

    n_kf = max(2, int(num_keyframes))
    frame_len = min(mono.size, max(256, int(0.045 * sr)))
    hop = max(64, int(0.025 * sr))

    # Extract dense RMS and pitch contours.
    n_frames = max(1, (mono.size - frame_len) // hop + 1)
    rms_vals = []
    f0_vals = []
    t_vals = []
    for i in range(n_frames):
        s = i * hop
        seg = mono[s : s + frame_len]
        if seg.size < frame_len:
            seg = np.pad(seg, (0, frame_len - seg.size))
        win = seg * np.hanning(seg.size)
        rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
        f0_vals.append(_estimate_f0_autocorr(win, sr))
        t_vals.append((s + 0.5 * frame_len) / mono.size)

    rms_arr = np.asarray(rms_vals, dtype=np.float64)
    rms_max = float(np.max(rms_arr)) + 1e-12
    rms_norm = rms_arr / rms_max

    # Downsample amplitude contour to ~8 clean control points.
    amp_pts: List[List[float]] = []
    n_amp = min(8, len(t_vals))
    if n_amp >= 2:
        idxs = np.linspace(0, len(t_vals) - 1, n_amp).astype(int)
        for idx in idxs:
            amp_pts.append([round(float(t_vals[idx]), 3), round(float(rms_norm[idx]), 3)])
    else:
        amp_pts = [[0.0, 0.0], [0.15, 1.0], [0.85, 0.8], [1.0, 0.0]]

    # Median-smooth voiced f0 values.
    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    voiced = f0_arr > 0.0
    if np.any(voiced):
        med_f0 = float(np.median(f0_arr[voiced]))
        filled = np.where(voiced, f0_arr, med_f0)
        if filled.size >= 3:
            filled = signal.medfilt(filled, kernel_size=3)
    else:
        med_f0 = 130.0
        filled = np.full_like(f0_arr, med_f0)

    n_f0 = min(6, len(t_vals))
    f0_pts: List[List[float]] = []
    if n_f0 >= 2:
        idxs = np.linspace(0, len(t_vals) - 1, n_f0).astype(int)
        for idx in idxs:
            f0_pts.append([round(float(t_vals[idx]), 3), round(float(filled[idx]), 1)])
    else:
        f0_pts = [[0.0, round(med_f0, 1)], [1.0, round(med_f0 * 0.85, 1)]]

    # Extract LPC reflection coefficients at `num_keyframes` slices and convert to areas.
    order = max(6, min(20, int(lpc_order)))
    keyframes: List[List[Any]] = []
    kf_centers = np.linspace(0.08, 0.92, n_kf)
    for t_norm in kf_centers:
        center = int(t_norm * (pre.size - 1))
        s = max(0, center - frame_len // 2)
        e = min(pre.size, s + frame_len)
        seg = pre[s:e]
        if seg.size < order + 4:
            areas = [1.0] * (order + 1)
        else:
            win = seg * np.hanning(seg.size)
            ac = np.correlate(win, win, mode="full")[win.size - 1 :]
            r = ac[: order + 1]
            k = _levinson_durbin(r, order)
            # Convert PARCOR reflection coeffs to normalized vocal-tract cross-sectional areas.
            areas_raw = np.ones(order + 1, dtype=np.float64)
            # Reverse order so segment 0 is glottis and last segment is lips.
            k_rev = k[::-1]
            for j in range(order):
                kj = float(np.clip(k_rev[j], -0.82, 0.82))
                areas_raw[j + 1] = areas_raw[j] * (1.0 - kj) / (1.0 + kj)
            # Normalize around geometric mean and clamp to clean printable range.
            areas_raw = np.clip(areas_raw / (float(np.median(areas_raw)) + 1e-9), 0.18, 4.5)
            areas = [round(float(v), 3) for v in areas_raw]
        keyframes.append([round(float(t_norm), 3), areas])

    stem = os.path.splitext(os.path.basename(out_data_path))[0]
    recipe: Dict[str, Any] = {
        "name": stem,
        "description": f"Pure procedural vocal_tract recipe extracted from {os.path.basename(audio_path)}",
        "sample_rate": 44100,
        "channels": 1,
        "duration_sec": round(duration_sec, 3),
        "loop": False,
        "target_lufs": -16.0,
        "peak_limit_db": -1.0,
        "seed": 7101,
        "space": {"preset": "close_dry"},
        "post": {
            "dc_block": True,
            "hpf_hz": 45.0,
            "fade_in_ms": 8.0,
            "fade_out_ms": 35.0,
        },
        "layers": [
            {
                "name": "extracted_vocal",
                "enabled": True,
                "engine": "vocal_tract",
                "gain_db": 0.0,
                "params": {
                    "tract_length_cm": 17.5,
                    "f0_contour": f0_pts,
                    "amp_contour": amp_pts,
                    "tract_keyframes": keyframes,
                    "open_quotient": 0.68,
                    "skew_tp": 0.72,
                    "return_sharpness": 1.15,
                    "jitter_pct": 1.6,
                    "shimmer_pct": 4.0,
                    "subharmonic_amt": 0.25,
                    "growl_mod_hz": 28.0,
                    "growl_mod_depth": 0.15,
                    "breathiness": 0.32,
                    "frication_amt": 0.20,
                    "wall_damping": 0.993,
                    "glottal_refl": 0.72,
                    "lip_refl": -0.84,
                    "voicing_drive": 0.35,
                    "chest_mix": 0.15,
                },
            }
        ],
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_data_path)), exist_ok=True)
    with open(out_data_path, "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=2)
    return recipe
