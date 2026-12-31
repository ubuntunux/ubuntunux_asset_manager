"""LUFS loudness metering, seamless looping, post-FX, true-peak limiting, and audit."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
from scipy import signal

from .io_ogg import read_audio

BAND_EDGES: tuple[tuple[str, float, float], ...] = (
    ("sub_db", 20.0, 100.0),
    ("low_db", 100.0, 400.0),
    ("mid_db", 400.0, 2000.0),
    ("presence_db", 2000.0, 6000.0),
    ("air_db", 6000.0, 16000.0),
)


def _ensure_2d(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    return arr


def _k_weighting_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting biquad cascade adapted to sample rate `sr`."""
    # Stage 1: acoustic head high-shelf (~+4 dB @ 1681.97 Hz)
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b0 = (vh + vb * k / q + k * k) / a0
    b1 = 2.0 * (k * k - vh) / a0
    b2 = (vh - vb * k / q + k * k) / a0
    a1 = 2.0 * (k * k - 1.0) / a0
    a2 = (1.0 - k / q + k * k) / a0
    sos1 = np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)

    # Stage 2: RLB high-pass (~38.135 Hz)
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2
    a2_2 = (1.0 - k2 / q_2 + k2 * k2) / a0_2
    sos2 = np.array([[b0_2, b1_2, b2_2, 1.0, a1_2, a2_2]], dtype=np.float64)

    return np.vstack([sos1, sos2])


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure integrated ITU-R BS.1770-4 loudness in LUFS."""
    x = _ensure_2d(audio)
    frames, channels = x.shape
    if frames == 0:
        return -70.0

    sos = _k_weighting_sos(sr)
    y = signal.sosfilt(sos, x, axis=0)
    # Channel weights: 1.0 for L/R/mono (per BS.1770-4 standard for <= 2 channels).
    power_per_frame = np.sum(y * y, axis=1)

    block_len = int(round(0.400 * sr))
    step_len = max(1, int(round(0.100 * sr)))

    if frames < block_len:
        mean_sq = float(np.mean(power_per_frame))
        if mean_sq <= 1e-12:
            return -70.0
        return -0.691 + 10.0 * math.log10(mean_sq)

    block_energies: List[float] = []
    for start in range(0, frames - block_len + 1, step_len):
        z = float(np.mean(power_per_frame[start : start + block_len]))
        block_energies.append(z)

    energies = np.asarray(block_energies, dtype=np.float64)
    loudnesses = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-12))

    abs_mask = loudnesses > -70.0
    if not np.any(abs_mask):
        return -70.0

    abs_mean = float(np.mean(energies[abs_mask]))
    rel_threshold = -0.691 + 10.0 * math.log10(max(abs_mean, 1e-12)) - 10.0

    rel_mask = abs_mask & (loudnesses > rel_threshold)
    if not np.any(rel_mask):
        return -0.691 + 10.0 * math.log10(max(abs_mean, 1e-12))

    gated_mean = float(np.mean(energies[rel_mask]))
    return -0.691 + 10.0 * math.log10(max(gated_mean, 1e-12))


def make_seamless_loop(
    audio: np.ndarray,
    sr: int,
    warmup_sec: float,
    loop_sec: float,
    xfade_sec: float,
) -> np.ndarray:
    """Slice [warmup : warmup + loop] and equal-power crossfade tail [warmup+loop : +xfade] into start."""
    x = _ensure_2d(audio)
    warmup = max(0, int(round(warmup_sec * sr)))
    loop_len = max(1, int(round(loop_sec * sr)))
    xfade_len = max(0, int(round(xfade_sec * sr)))
    xfade_len = min(xfade_len, loop_len // 2)

    needed = warmup + loop_len + xfade_len
    if x.shape[0] < needed:
        raise ValueError(
            f"Buffer too short for seamless loop: have {x.shape[0]}, need {needed}"
        )

    out = x[warmup : warmup + loop_len].copy()
    if xfade_len > 0:
        tail = x[warmup + loop_len : warmup + loop_len + xfade_len]
        theta = np.linspace(0.0, 0.5 * math.pi, xfade_len, endpoint=False, dtype=np.float64)
        fade_in = np.sin(theta)[:, np.newaxis]
        fade_out = np.cos(theta)[:, np.newaxis]
        # Start transitions from tail (end of pre-loop) smoothly into body start.
        out[:xfade_len] = tail * fade_out + out[:xfade_len] * fade_in

    return out.astype(np.float32)


def _dc_block(x: np.ndarray, sr: int, cutoff_hz: float = 12.0) -> np.ndarray:
    r = math.exp(-2.0 * math.pi * cutoff_hz / sr)
    b = np.array([1.0, -1.0], dtype=np.float64)
    a = np.array([1.0, -r], dtype=np.float64)
    return signal.lfilter(b, a, x, axis=0)


def _apply_tilt_eq(x: np.ndarray, sr: int, tilt_db: float, pivot_hz: float = 1000.0) -> np.ndarray:
    """Gentle 1st-order shelf tilt EQ (positive tilts brighter, negative warmer)."""
    if abs(tilt_db) < 0.05:
        return x
    gain = 10.0 ** (tilt_db / 40.0)
    k = math.tan(math.pi * min(pivot_hz, sr * 0.45) / sr)
    # High-shelf (+tilt_db/2) and complementary low-shelf (-tilt_db/2).
    vh_hi = gain
    vb_hi = math.sqrt(vh_hi)
    q = 0.7071067811865475
    a0 = 1.0 + k / q + k * k
    sos_hi = np.array(
        [[
            (vh_hi + vb_hi * k / q + k * k) / a0,
            2.0 * (k * k - vh_hi) / a0,
            (vh_hi - vb_hi * k / q + k * k) / a0,
            1.0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0,
        ]],
        dtype=np.float64,
    )
    return signal.sosfilt(sos_hi, x, axis=0)


PEDALBOARD_PRESETS: Dict[str, Dict[str, Any]] = {
    "creature": {
        "hpf_hz": 36.0,
        "low_shelf_hz": 120.0,
        "low_shelf_db": 2.0,
        "peak_eq": [{"freq_hz": 320.0, "gain_db": -1.5, "q": 1.2}, {"freq_hz": 2400.0, "gain_db": 1.8, "q": 1.1}],
        "compressor": {"threshold_db": -18.0, "ratio": 3.2, "attack_ms": 8.0, "release_ms": 110.0},
        "distortion_db": 2.5,
    },
    "vocal": {
        "hpf_hz": 75.0,
        "peak_eq": [{"freq_hz": 300.0, "gain_db": -1.5, "q": 1.4}, {"freq_hz": 2800.0, "gain_db": 1.5, "q": 1.2}],
        "compressor": {"threshold_db": -20.0, "ratio": 2.6, "attack_ms": 10.0, "release_ms": 95.0},
        "distortion_db": 0.8,
    },
    "sfx": {
        "hpf_hz": 45.0,
        "peak_eq": [{"freq_hz": 180.0, "gain_db": 1.2, "q": 1.0}, {"freq_hz": 4200.0, "gain_db": 1.5, "q": 1.0}],
        "compressor": {"threshold_db": -16.0, "ratio": 3.5, "attack_ms": 4.0, "release_ms": 75.0},
        "distortion_db": 1.8,
    },
    "ambient": {
        "hpf_hz": 32.0,
        "high_shelf_hz": 9000.0,
        "high_shelf_db": -1.2,
        "compressor": {"threshold_db": -24.0, "ratio": 1.8, "attack_ms": 25.0, "release_ms": 220.0},
        "distortion_db": 0.0,
    },
}


def _apply_pedalboard_strip(x: np.ndarray, sr: int, pb_cfg: Dict[str, Any] | str) -> np.ndarray:
    """Apply optional Spotify pedalboard channel strip (graceful no-op if unavailable)."""
    cfg = dict(PEDALBOARD_PRESETS.get(pb_cfg, {})) if isinstance(pb_cfg, str) else dict(pb_cfg)
    if not cfg:
        return x
    try:
        from pedalboard import (
            Compressor,
            Distortion,
            HighShelfFilter,
            HighpassFilter,
            Limiter,
            LowShelfFilter,
            PeakFilter,
            Pedalboard,
        )
    except ImportError:
        return x

    plugins: List[Any] = []
    if float(cfg.get("hpf_hz", 0.0)) > 5.0:
        plugins.append(HighpassFilter(cutoff_frequency_hz=float(cfg["hpf_hz"])))
    if abs(float(cfg.get("low_shelf_db", 0.0))) > 0.05:
        plugins.append(
            LowShelfFilter(
                cutoff_frequency_hz=float(cfg.get("low_shelf_hz", 120.0)),
                gain_db=float(cfg["low_shelf_db"]),
            )
        )
    for eq in cfg.get("peak_eq", []) or []:
        if abs(float(eq.get("gain_db", 0.0))) > 0.05:
            plugins.append(
                PeakFilter(
                    cutoff_frequency_hz=float(eq["freq_hz"]),
                    gain_db=float(eq["gain_db"]),
                    q=float(eq.get("q", 1.0)),
                )
            )
    if abs(float(cfg.get("high_shelf_db", 0.0))) > 0.05:
        plugins.append(
            HighShelfFilter(
                cutoff_frequency_hz=float(cfg.get("high_shelf_hz", 8000.0)),
                gain_db=float(cfg["high_shelf_db"]),
            )
        )
    comp = cfg.get("compressor")
    if isinstance(comp, dict):
        plugins.append(
            Compressor(
                threshold_db=float(comp.get("threshold_db", -18.0)),
                ratio=float(comp.get("ratio", 2.5)),
                attack_ms=float(comp.get("attack_ms", 8.0)),
                release_ms=float(comp.get("release_ms", 100.0)),
            )
        )
    dist_db = float(cfg.get("distortion_db", 0.0))
    if dist_db > 0.05:
        plugins.append(Distortion(drive_db=dist_db))
    if "limiter_db" in cfg:
        plugins.append(Limiter(threshold_db=float(cfg["limiter_db"])))
    if not plugins:
        return x

    board = Pedalboard(plugins)
    # Pedalboard expects (channels, frames) float32.
    buf = np.ascontiguousarray(x.T, dtype=np.float32)
    processed = board(buf, sample_rate=float(sr))
    return np.ascontiguousarray(processed.T, dtype=np.float64)


def apply_post_fx(
    audio: np.ndarray,
    sr: int,
    post_cfg: Dict[str, Any] | None = None,
    is_loop: bool = False,
) -> np.ndarray:
    """Apply DC blocking, filtering, optional pedalboard strip, gentle saturation, trim, and fades."""
    x = _ensure_2d(audio)
    cfg = post_cfg or {}

    if cfg.get("dc_block", True):
        x = _dc_block(x, sr, float(cfg.get("dc_cutoff_hz", 12.0)))

    nyq = 0.5 * sr
    hpf_hz = float(cfg.get("hpf_hz", 0.0))
    if hpf_hz > 5.0 and hpf_hz < nyq * 0.9:
        sos = signal.butter(2, hpf_hz / nyq, btype="highpass", output="sos")
        x = signal.sosfilt(sos, x, axis=0)

    lpf_hz = float(cfg.get("lpf_hz", 0.0))
    if lpf_hz > 50.0 and lpf_hz < nyq * 0.95:
        sos = signal.butter(2, lpf_hz / nyq, btype="lowpass", output="sos")
        x = signal.sosfilt(sos, x, axis=0)

    tilt_db = float(cfg.get("tilt_db", 0.0))
    if abs(tilt_db) >= 0.05:
        x = _apply_tilt_eq(x, sr, tilt_db, float(cfg.get("tilt_pivot_hz", 1000.0)))

    if cfg.get("pedalboard"):
        x = _apply_pedalboard_strip(x, sr, cfg["pedalboard"])

    drive = float(cfg.get("saturation_drive", 0.0))
    if drive > 0.01:
        norm = math.tanh(drive)
        x = np.tanh(x * drive) / max(norm, 1e-6)

    if not is_loop and cfg.get("trim_silence", False):
        thresh_db = float(cfg.get("trim_threshold_db", -55.0))
        thresh = 10.0 ** (thresh_db / 20.0)
        peak_env = np.max(np.abs(x), axis=1)
        active = np.where(peak_env > thresh)[0]
        if active.size > 0:
            pad_head = int(round(float(cfg.get("trim_pad_head_ms", 4.0)) * 1e-3 * sr))
            pad_tail = int(round(float(cfg.get("trim_pad_tail_ms", 30.0)) * 1e-3 * sr))
            start = max(0, int(active[0]) - pad_head)
            end = min(x.shape[0], int(active[-1]) + 1 + pad_tail)
            if end > start:
                x = x[start:end]

    if not is_loop:
        fade_in_ms = float(cfg.get("fade_in_ms", 2.0))
        fade_out_ms = float(cfg.get("fade_out_ms", 12.0))
        fi = min(x.shape[0] // 2, max(0, int(round(fade_in_ms * 1e-3 * sr))))
        fo = min(x.shape[0] // 2, max(0, int(round(fade_out_ms * 1e-3 * sr))))
        if fi > 0:
            env = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi, dtype=np.float64)))
            x[:fi] *= env[:, np.newaxis]
        if fo > 0:
            env = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float64)))
            x[-fo:] *= env[:, np.newaxis]

    return x.astype(np.float32)


def _soft_limit(x: np.ndarray, ceiling: float, knee: float = 0.72) -> np.ndarray:
    """Smooth odd-symmetric soft-knee ceiling limiter that strictly stays <= ceiling."""
    abs_x = np.abs(x)
    knee_pt = ceiling * knee
    headroom = ceiling - knee_pt
    if headroom <= 1e-9:
        return np.clip(x, -ceiling, ceiling)
    over = np.maximum(0.0, abs_x - knee_pt)
    compressed = np.where(
        abs_x <= knee_pt,
        abs_x,
        knee_pt + headroom * np.tanh(over / headroom),
    )
    return np.sign(x) * compressed


def _true_peak(x: np.ndarray) -> float:
    """Estimate 4x oversampled true peak amplitude."""
    if x.shape[0] < 8:
        return float(np.max(np.abs(x))) if x.size else 0.0
    up = signal.resample_poly(x, 4, 1, axis=0)
    return float(np.max(np.abs(up)))


def master_audio(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    peak_limit_db: float = -1.5,
) -> np.ndarray:
    """Normalize integrated loudness to `target_lufs` with smooth true-peak limiting."""
    x = _ensure_2d(audio)
    if x.size == 0:
        return x.astype(np.float32)

    ceiling = 10.0 ** (peak_limit_db / 20.0)
    cur_lufs = measure_lufs(x, sr)
    if cur_lufs <= -68.0:
        # Essentially silent; avoid amplifying numerical noise.
        peak = float(np.max(np.abs(x)))
        if peak > ceiling:
            x = x * (ceiling / peak)
        return x.astype(np.float32)

    gain_db = float(target_lufs) - cur_lufs
    # Guard against extreme gain boosts on tiny signals.
    gain_db = max(-36.0, min(36.0, gain_db))
    x = x * (10.0 ** (gain_db / 20.0))

    # Iterative soft-knee limiting + loudness makeup so high-crest transients reach target LUFS safely.
    for _ in range(5):
        pk = float(np.max(np.abs(x)))
        if pk > ceiling * 0.78:
            x = _soft_limit(x, ceiling, knee=0.65)
        tp = _true_peak(x)
        if tp > ceiling:
            x = x * (ceiling / (tp * 1.005))
        err = float(target_lufs) - measure_lufs(x, sr)
        if abs(err) < 0.25:
            break
        if err > 0.0:
            step_db = min(err * 0.9, 3.5)
            x = x * (10.0 ** (step_db / 20.0))
        else:
            x = x * (10.0 ** (err / 20.0))

    # Final soft limit & hard safety check against 4x oversampled inter-sample peaks.
    if float(np.max(np.abs(x))) > ceiling * 0.92:
        x = _soft_limit(x, ceiling, knee=0.65)
    tp = _true_peak(x)
    if tp > ceiling:
        x = x * (ceiling / (tp * 1.002))
    return np.clip(x, -ceiling, ceiling).astype(np.float32)


def _band_rms_db(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    nyq = 0.5 * sr
    lo = max(20.0, min(lo_hz, nyq * 0.85))
    hi = max(lo + 10.0, min(hi_hz, nyq * 0.94))
    if x.size < 32:
        return -90.0
    sos = signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    y = signal.sosfilt(sos, x)
    rms = float(np.sqrt(np.mean(y * y)))
    return 20.0 * math.log10(max(rms, 1e-12))


def _envelope_mod_stats(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> tuple[float, float]:
    """Return (peak_mod_hz, modulation_depth) for a bandpass-filtered mono signal."""
    nyq = 0.5 * sr
    lo = max(20.0, min(lo_hz, nyq * 0.82))
    hi = max(lo + 20.0, min(hi_hz, nyq * 0.92))
    if x.size < 256:
        return 0.0, 0.0
    sos = signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    y = signal.sosfilt(sos, x)
    env = np.abs(signal.hilbert(y))
    env_mean = float(np.mean(env))
    if env_mean <= 1e-7:
        return 0.0, 0.0
    # Decimate envelope to ~441 Hz for fast Welch modulation spectrum.
    decim = max(1, int(round(sr / 441.0)))
    env_ds = signal.resample_poly(env, 1, decim) if decim > 1 else env
    fs_ds = sr / decim
    env_ac = env_ds - float(np.mean(env_ds))
    depth = float(np.std(env_ac) / (float(np.mean(env_ds)) + 1e-9))
    if env_ac.size < 32:
        return 0.0, round(depth, 3)
    f, p = signal.welch(env_ac, fs=fs_ds, nperseg=min(env_ac.size, 2048))
    mask = (f >= 0.3) & (f <= min(60.0, fs_ds * 0.45))
    if not np.any(mask):
        return 0.0, round(depth, 3)
    pk_hz = float(f[mask][int(np.argmax(p[mask]))])
    return round(pk_hz, 2), round(depth, 3)


def _measure_periodicity(x: np.ndarray, sr: int, f_min: float = 50.0, f_max: float = 400.0) -> float:
    """Normalized autocorrelation peak strength in [f_min, f_max] Hz pitch lag range."""
    if x.size < 512:
        return 0.0
    # Analyze central active slice (up to 4096 samples or 0.12 s).
    seg_len = min(x.size, max(1024, min(8192, int(0.15 * sr))))
    # Pick highest-energy window so leading silence doesn't skew periodicity.
    best_s = max(0, (x.size - seg_len) // 2)
    step = max(128, seg_len // 4)
    best_e = -1.0
    for s in range(0, max(1, x.size - seg_len + 1), step):
        e = float(np.mean(x[s : s + seg_len] ** 2))
        if e > best_e:
            best_e = e
            best_s = s
    seg = x[best_s : best_s + seg_len]
    seg = seg - float(np.mean(seg))
    denom = float(np.dot(seg, seg))
    if denom <= 1e-12:
        return 0.0
    ac = np.correlate(seg, seg, mode="full")[seg.size - 1 :] / denom
    lo = max(1, int(sr / f_max))
    hi = min(ac.size - 1, int(sr / f_min))
    if hi <= lo:
        return 0.0
    return round(float(np.clip(np.max(ac[lo : hi + 1]), 0.0, 1.0)), 3)


def _log_mel_matrix(x: np.ndarray, sr: int, n_fft: int = 1024, n_mels: int = 40) -> np.ndarray:
    """Compute compact log-Mel magnitude matrix (n_mels, frames) with zero extra dependencies."""
    if x.size < n_fft:
        pad = np.pad(x, (0, n_fft - x.size))
    else:
        pad = x
    hop = max(64, n_fft // 4)
    freqs, _, zxx = signal.stft(pad, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft, boundary=None)
    mag = np.abs(zxx)
    if mag.shape[1] == 0:
        return np.zeros((n_mels, 1), dtype=np.float64)

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(_hz_to_mel(40.0), _hz_to_mel(min(12000.0, sr * 0.46)), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts], dtype=np.float64)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        f_lo, f_mid, f_hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_lo) / max(f_mid - f_lo, 1e-6)
        dn = (f_hi - freqs) / max(f_hi - f_mid, 1e-6)
        fb[m, :] = np.maximum(0.0, np.minimum(up, dn))
    mel_spec = fb @ mag
    return 20.0 * np.log10(np.maximum(mel_spec, 1e-5))


def compare_arrays(
    ref_mono: np.ndarray,
    ref_sr: int,
    cand_mono: np.ndarray,
    cand_sr: int,
) -> Dict[str, Any]:
    """Compare two mono signals via Multi-Res STFT, log-Mel L1, bands, envelope corr, and periodicity."""
    r = np.asarray(ref_mono, dtype=np.float64).ravel()
    c = np.asarray(cand_mono, dtype=np.float64).ravel()
    sr = int(ref_sr)
    if int(cand_sr) != sr and c.size > 8:
        c = signal.resample_poly(c, sr, int(cand_sr))

    # RMS-normalize both so comparison focuses on timbre & dynamics rather than gain.
    r_rms = float(np.sqrt(np.mean(r * r))) + 1e-12
    c_rms = float(np.sqrt(np.mean(c * c))) + 1e-12
    r = r / r_rms
    c = c / c_rms

    target_len = min(r.size, c.size)
    if target_len < 64:
        return {
            "similarity_score": 0.0,
            "stft_l1_db": 60.0,
            "mel_l1_db": 60.0,
            "mean_band_diff_db": 60.0,
            "band_diff_db": {},
            "centroid_ref_hz": 0.0,
            "centroid_cand_hz": 0.0,
            "centroid_ratio": 1.0,
            "env_corr": 0.0,
            "periodicity_ref": 0.0,
            "periodicity_cand": 0.0,
            "periodicity_diff": 0.0,
        }
    r_seg = r[:target_len]
    c_seg = c[:target_len]

    # Multi-resolution STFT log-magnitude L1 (dB).
    stft_errs: List[float] = []
    for n_fft in (512, 2048, 4096):
        if target_len < n_fft:
            continue
        hop = max(64, n_fft // 4)
        _, _, zr = signal.stft(r_seg, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
        _, _, zc = signal.stft(c_seg, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
        lr = 20.0 * np.log10(np.maximum(np.abs(zr), 1e-4))
        lc = 20.0 * np.log10(np.maximum(np.abs(zc), 1e-4))
        stft_errs.append(float(np.mean(np.abs(lr - lc))))
    stft_l1_db = float(np.mean(stft_errs)) if stft_errs else 20.0

    # 40-band log-Mel L1 (dB).
    mel_r = _log_mel_matrix(r_seg, sr, n_fft=min(1024, max(256, 2 ** int(math.log2(target_len)))), n_mels=40)
    mel_c = _log_mel_matrix(c_seg, sr, n_fft=min(1024, max(256, 2 ** int(math.log2(target_len)))), n_mels=40)
    min_f = min(mel_r.shape[1], mel_c.shape[1])
    mel_l1_db = float(np.mean(np.abs(mel_r[:, :min_f] - mel_c[:, :min_f])))

    # Per-band dB difference.
    band_diff_db: Dict[str, float] = {}
    for name, lo, hi in BAND_EDGES:
        dr = _band_rms_db(r_seg, sr, lo, hi)
        dc = _band_rms_db(c_seg, sr, lo, hi)
        band_diff_db[name] = round(dc - dr, 2)
    mean_band_diff_db = float(np.mean([abs(v) for v in band_diff_db.values()]))

    # Spectral centroid ratio.
    def _centroid(sig: np.ndarray) -> float:
        win = np.hanning(min(sig.size, 65536))
        seg = sig[: win.size] * win
        sp = np.abs(np.fft.rfft(seg)) ** 2
        fr = np.fft.rfftfreq(seg.size, d=1.0 / sr)
        return float(np.sum(fr * sp) / (np.sum(sp) + 1e-18))

    cen_r = _centroid(r_seg)
    cen_c = _centroid(c_seg)
    cen_ratio = cen_c / max(cen_r, 1.0)

    # RMS envelope Pearson correlation (20 ms bins).
    win_e = max(32, int(round(0.02 * sr)))
    n_bins = max(2, target_len // win_e)
    env_r = np.array([float(np.sqrt(np.mean(r_seg[i * win_e : (i + 1) * win_e] ** 2))) for i in range(n_bins)])
    env_c = np.array([float(np.sqrt(np.mean(c_seg[i * win_e : (i + 1) * win_e] ** 2))) for i in range(n_bins)])
    if np.std(env_r) > 1e-9 and np.std(env_c) > 1e-9:
        env_corr = float(np.corrcoef(env_r, env_c)[0, 1])
    else:
        env_corr = 0.0

    per_r = _measure_periodicity(r_seg, sr)
    per_c = _measure_periodicity(c_seg, sr)
    per_diff = abs(per_c - per_r)

    # Composite similarity score (0..100).
    score = 100.0
    score -= min(35.0, mel_l1_db * 1.4)
    score -= min(25.0, mean_band_diff_db * 1.2)
    score -= min(18.0, abs(math.log(max(cen_ratio, 1e-3))) * 12.0)
    score -= min(12.0, max(0.0, 1.0 - env_corr) * 10.0)
    score -= min(10.0, per_diff * 25.0)
    score = max(0.0, min(100.0, score))

    return {
        "similarity_score": round(score, 1),
        "stft_l1_db": round(stft_l1_db, 2),
        "mel_l1_db": round(mel_l1_db, 2),
        "mean_band_diff_db": round(mean_band_diff_db, 2),
        "band_diff_db": band_diff_db,
        "centroid_ref_hz": round(cen_r, 1),
        "centroid_cand_hz": round(cen_c, 1),
        "centroid_ratio": round(cen_ratio, 3),
        "env_corr": round(env_corr, 3),
        "periodicity_ref": per_r,
        "periodicity_cand": per_c,
        "periodicity_diff": round(per_diff, 3),
    }


def compare_audio(ref_path: str, cand_path: str) -> Dict[str, Any]:
    """Compare two audio files on disk."""
    r_data, r_sr = read_audio(ref_path)
    c_data, c_sr = read_audio(cand_path)
    r_mono = np.mean(r_data.astype(np.float64), axis=1) if r_data.ndim == 2 else r_data.astype(np.float64)
    c_mono = np.mean(c_data.astype(np.float64), axis=1) if c_data.ndim == 2 else c_data.astype(np.float64)
    out = compare_arrays(r_mono, r_sr, c_mono, c_sr)
    out["ref_path"] = ref_path
    out["cand_path"] = cand_path
    return out


def audit_audio(
    path: str,
    is_loop: bool = False,
    target_lufs: float | None = None,
    profile: str | None = None,
) -> Dict[str, Any]:
    """Read back a rendered audio file and compute basic + perceptual acoustic quality metrics."""
    data, sr = read_audio(path)
    x = _ensure_2d(data)
    frames, channels = x.shape
    duration_s = frames / sr if sr > 0 else 0.0
    mono = np.mean(x, axis=1) if frames > 0 else np.zeros(0, dtype=np.float64)

    peak = float(np.max(np.abs(x))) if x.size else 0.0
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    crest_db = peak_db - rms_db
    dc_offset = float(np.mean(mono)) if mono.size else 0.0
    lufs = measure_lufs(x, sr)

    # Spectral centroid & band energies (relative to total energy).
    bands: Dict[str, float] = {name: -90.0 for name, _, _ in BAND_EDGES}
    centroid_hz = 0.0
    if mono.size >= 64:
        win = np.hanning(min(mono.size, 65536))
        seg = mono[: win.size] * win
        spec = np.abs(np.fft.rfft(seg)) ** 2
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
        total_e = float(np.sum(spec)) + 1e-18
        centroid_hz = float(np.sum(freqs * spec) / total_e)
        for name, lo, hi in BAND_EDGES:
            mask = (freqs >= lo) & (freqs < min(hi, sr * 0.49))
            if np.any(mask):
                band_e = float(np.sum(spec[mask]))
                bands[name] = round(10.0 * math.log10(max(band_e / total_e, 1e-12)), 2)

    # Perceptual modulation & periodicity diagnostics.
    low_mod_hz, low_mod_depth = _envelope_mod_stats(mono, sr, 40.0, 200.0)
    hi_mod_hz, hi_mod_depth = _envelope_mod_stats(mono, sr, 1000.0, 6000.0)
    full_mod_hz, full_mod_depth = _envelope_mod_stats(mono, sr, 80.0, 4000.0)
    periodicity = _measure_periodicity(mono, sr, 50.0, 400.0)
    low_vs_high_db = round(
        _band_rms_db(mono, sr, 40.0, 200.0) - _band_rms_db(mono, sr, 1000.0, 6000.0),
        2,
    )

    loop_seam_ratio = 0.0
    loop_jump_ratio = 0.0
    loop_seam_vs_p95 = 0.0
    if is_loop and frames >= 4:
        jump_vec = x[0] - x[-1]
        loop_jump_ratio = float(np.max(np.abs(jump_vec))) / max(rms, 1e-9)
        expected_step = 0.5 * ((x[1] - x[0]) + (x[-1] - x[-2]))
        seam_err = float(np.max(np.abs(jump_vec - expected_step)))
        loop_seam_ratio = seam_err / max(rms, 1e-9)
        d2 = np.abs(x[2:] - 2.0 * x[1:-1] + x[:-2])
        p95_d2 = float(np.percentile(d2, 95)) + 1e-9
        loop_seam_vs_p95 = seam_err / p95_d2

    warnings: List[str] = []
    if not np.all(np.isfinite(x)):
        warnings.append("non_finite_samples")
    if peak_db > -0.3:
        warnings.append(f"near_or_above_clipping:{peak_db:.2f}dB")
    if rms < 1e-4:
        warnings.append("near_silent")
    if abs(dc_offset) > 0.015:
        warnings.append(f"dc_offset:{dc_offset:.4f}")
    if is_loop and loop_seam_ratio > 0.15 and loop_seam_vs_p95 > 1.5:
        warnings.append(f"loop_seam_high:{loop_seam_ratio:.3f}({loop_seam_vs_p95:.2f}xp95)")
    if target_lufs is not None and abs(lufs - target_lufs) > 2.0:
        warnings.append(f"lufs_drift:{lufs:.2f}_vs_{target_lufs:.2f}")

    # Perceptual profile checks catch synthesis defects that pass basic loudness/clipping checks.
    if profile == "fire":
        if 3.0 <= low_mod_hz <= 15.0 and low_mod_depth > 0.45 and low_vs_high_db > 1.0:
            warnings.append(
                f"wind_buffeting:low_mod={low_mod_hz}Hz@{low_mod_depth:.2f},low_vs_hi={low_vs_high_db:+.1f}dB"
            )
        if hi_mod_depth < 0.55:
            warnings.append(f"flat_crackle_texture:hi_mod_depth={hi_mod_depth:.2f}")
    elif profile == "vocal_growl":
        if periodicity > 0.65:
            warnings.append(f"too_buzzy_periodic:{periodicity:.3f}")
        if centroid_hz > 1400.0:
            warnings.append(f"too_bright_hissy:{centroid_hz:.1f}Hz")
        if full_mod_depth < 0.50:
            warnings.append(f"flat_unphrased:env_depth={full_mod_depth:.2f}")

    return {
        "path": path,
        "profile": profile,
        "ok": len(warnings) == 0,
        "duration_s": round(duration_s, 4),
        "sr": sr,
        "channels": channels,
        "lufs": round(lufs, 2),
        "peak_db": round(peak_db, 2),
        "rms_db": round(rms_db, 2),
        "crest_db": round(crest_db, 2),
        "dc_offset": round(dc_offset, 5),
        "centroid_hz": round(centroid_hz, 1),
        "bands": bands,
        "env_mod_low": {"peak_hz": low_mod_hz, "depth": low_mod_depth},
        "env_mod_high": {"peak_hz": hi_mod_hz, "depth": hi_mod_depth},
        "env_mod_full": {"peak_hz": full_mod_hz, "depth": full_mod_depth},
        "periodicity": periodicity,
        "low_vs_high_db": low_vs_high_db,
        "loop_seam_ratio": round(loop_seam_ratio, 4) if is_loop else None,
        "loop_jump_ratio": round(loop_jump_ratio, 4) if is_loop else None,
        "loop_seam_vs_p95": round(loop_seam_vs_p95, 2) if is_loop else None,
        "warnings": warnings,
    }
