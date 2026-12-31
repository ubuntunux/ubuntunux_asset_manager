"""Biophysical glottal source + aperiodic ventricular chaos + 2x-oversampled Kelly-Lochbaum 1D tube."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
from numba import njit
from scipy import signal


def _eval_contour(points: List[List[float]], norm_t: np.ndarray, default_val: float) -> np.ndarray:
    if not points:
        return np.full_like(norm_t, default_val, dtype=np.float64)
    pts = sorted(points, key=lambda p: float(p[0]))
    xs = np.asarray([float(p[0]) for p in pts], dtype=np.float64)
    ys = np.asarray([float(p[1]) for p in pts], dtype=np.float64)
    return np.interp(norm_t, xs, ys)


def _resample_areas(keyframes: List[List[Any]], n_seg: int, frames: int) -> np.ndarray:
    """Interpolate time-varying tract cross-sectional areas to shape (frames, n_seg)."""
    if not keyframes:
        base = np.linspace(0.7, 1.4, n_seg, dtype=np.float64)
        return np.tile(base, (frames, 1))

    pts = sorted(keyframes, key=lambda kf: float(kf[0]))
    times = np.asarray([float(kf[0]) for kf in pts], dtype=np.float64)
    pos_dst = np.linspace(0.0, 1.0, n_seg)

    res_kf = np.empty((len(pts), n_seg), dtype=np.float64)
    for idx, kf in enumerate(pts):
        raw = np.asarray([max(0.05, float(v)) for v in kf[1]], dtype=np.float64)
        if raw.size == 1:
            res_kf[idx, :] = raw[0]
        else:
            pos_src = np.linspace(0.0, 1.0, raw.size)
            res_kf[idx, :] = np.interp(pos_dst, pos_src, raw)

    t_norm = np.linspace(0.0, 1.0, frames, dtype=np.float64)
    out = np.empty((frames, n_seg), dtype=np.float64)
    for s in range(n_seg):
        out[:, s] = np.interp(t_norm, times, res_kf[:, s])
    return out


@njit(cache=True)
def _kl_vocal_synth(
    f0_arr: np.ndarray,
    amp_arr: np.ndarray,
    areas_arr: np.ndarray,
    noise_asp: np.ndarray,
    noise_fric: np.ndarray,
    noise_rasp: np.ndarray,
    jitter_slow: np.ndarray,
    jitter_fast: np.ndarray,
    ventricular_env: np.ndarray,
    biph_drift: np.ndarray,
    sr_int: int,
    open_quotient: float,
    skew_tp: float,
    return_sharpness: float,
    jitter_pct: float,
    shimmer_pct: float,
    subharmonic_amt: float,
    ventricular_depth: float,
    rasp_noise_amt: float,
    biphonation_amt: float,
    breathiness: float,
    frication_amt: float,
    wall_damping: float,
    glottal_refl: float,
    lip_refl: float,
    voicing_drive: float,
) -> np.ndarray:
    """Asymmetric glottal flow + aperiodic false-fold roughness + passive Kelly-Lochbaum tube."""
    frames = f0_arr.shape[0]
    n_seg = areas_arr.shape[1]
    out = np.zeros(frames, dtype=np.float64)

    fwd = np.zeros(n_seg, dtype=np.float64)
    bwd = np.zeros(n_seg, dtype=np.float64)
    fwd_next = np.zeros(n_seg, dtype=np.float64)
    bwd_next = np.zeros(n_seg, dtype=np.float64)

    phase = 0.0
    biph_phase = 0.0
    cycle_idx = 0
    cyc_jitter = 0.0
    cyc_shimmer = 1.0
    cyc_sub_rand = 1.0
    two_pi = 2.0 * math.pi
    dt = 1.0 / sr_int

    lip_prev = 0.0
    dc_x = 0.0
    dc_y = 0.0

    oq = min(0.92, max(0.30, open_quotient))
    tp = min(oq * 0.85, max(0.15, oq * skew_tp))
    te = oq

    j_pct = min(20.0, max(0.0, jitter_pct))
    s_pct = min(30.0, max(0.0, shimmer_pct))
    v_depth = min(0.92, max(0.0, ventricular_depth))
    bp_amt = min(0.85, max(0.0, biphonation_amt))

    for n in range(frames):
        f0 = f0_arr[n]
        if f0 < 20.0:
            f0 = 20.0
        amp = amp_arr[n]

        # Organic cycle-to-cycle jitter (slow drift + fast per-cycle perturbation).
        eff_f0 = f0 * (1.0 + cyc_jitter)
        if eff_f0 < 18.0:
            eff_f0 = 18.0
        phase += eff_f0 * dt
        if phase >= 1.0:
            phase -= 1.0
            cycle_idx += 1
            j_mix = 0.55 * jitter_slow[n] + 0.70 * jitter_fast[n]
            cyc_jitter = j_mix * j_pct * 0.01
            if cyc_jitter < -0.35:
                cyc_jitter = -0.35
            elif cyc_jitter > 0.35:
                cyc_jitter = 0.35
            cyc_shimmer = 1.0 + (0.45 * jitter_slow[n] + 0.75 * jitter_fast[n]) * s_pct * 0.01
            if cyc_shimmer < 0.25:
                cyc_shimmer = 0.25
            elif cyc_shimmer > 1.85:
                cyc_shimmer = 1.85
            cyc_sub_rand = 0.82 + 0.36 * abs(jitter_fast[n])

        # Weakly randomized period-doubling subharmonic roughness.
        sub_gain = 1.0
        if subharmonic_amt > 1e-4:
            if (cycle_idx & 1) == 1:
                sub_gain = 1.0 - 0.65 * subharmonic_amt * min(1.2, cyc_sub_rand)
            else:
                sub_gain = 1.0 + 0.22 * subharmonic_amt

        # Aperiodic ventricular / false-fold rattle envelope (replaces periodic sinusoidal buzz).
        v_env = 1.0
        if v_depth > 1e-4:
            v_env = 1.0 - v_depth * ventricular_env[n]
            if v_env < 0.12:
                v_env = 0.12

        # Asymmetric LF/Rosenberg glottal flow derivative pulse.
        u_d = 0.0
        open_mask = 0.0
        if phase < tp:
            x = phase / tp
            u_d = math.sin(math.pi * x * 0.5) * 0.72 + 0.28 * x
            open_mask = x
        elif phase < te:
            x = (phase - tp) / max(1e-4, te - tp)
            u_d = math.cos(math.pi * x * 0.5) - return_sharpness * (x ** 2.2)
            open_mask = 1.0 - 0.3 * x
        else:
            x = (phase - te) / max(1e-4, 1.0 - te)
            u_d = -return_sharpness * math.exp(-5.5 * x)
            open_mask = 0.12 * math.exp(-4.0 * x)

        # Inharmonic ventricular fold biphonation (~0.38-0.46 * f0 with drifting ratio).
        biph_sig = 0.0
        if bp_amt > 1e-4:
            biph_ratio = 0.42 + 0.04 * biph_drift[n]
            biph_phase += (f0 * biph_ratio) * dt
            if biph_phase >= 1.0:
                biph_phase -= 1.0
            # Soft asymmetric pulse to break periodicity without synthetic sine feel.
            bp_raw = math.sin(two_pi * biph_phase) + 0.45 * math.sin(2.0 * two_pi * biph_phase + 0.6)
            biph_sig = bp_raw * bp_amt * (0.45 + 0.55 * abs(noise_rasp[n]))

        # Multiplicative glottal-flow turbulence BEFORE waveguide so rasp resonates through tract.
        rasp = 0.0
        if rasp_noise_amt > 1e-4:
            rasp = (abs(u_d) + 0.25 * open_mask) * noise_rasp[n] * rasp_noise_amt * 0.95

        glottal = (u_d * sub_gain * cyc_shimmer + biph_sig + rasp) * v_env
        if voicing_drive > 0.01:
            glottal = math.tanh(glottal * (1.0 + voicing_drive)) / math.tanh(1.0 + voicing_drive)

        asp = noise_asp[n] * breathiness * (0.30 + 0.70 * open_mask) * 0.55
        src = (glottal + asp) * amp

        # Track narrowest constriction segment for frication noise injection.
        min_area = 1e9
        min_idx = n_seg - 2
        for i in range(1, n_seg - 1):
            a_i = areas_arr[n, i]
            if a_i < min_area:
                min_area = a_i
                min_idx = i

        # Inject glottal wave at tube segment 0 (with glottal reflection).
        fwd_next[0] = src + glottal_refl * bwd[0]

        # Exact energy-conserving Kelly-Lochbaum pressure scattering at interior junctions.
        for i in range(n_seg - 1):
            ai = areas_arr[n, i]
            aj = areas_arr[n, i + 1]
            denom = ai + aj
            if denom < 1e-6:
                r = 0.0
            else:
                r = (ai - aj) / denom
            if r > 0.95:
                r = 0.95
            elif r < -0.95:
                r = -0.95
            w = r * (fwd[i] - bwd[i + 1])
            fwd_next[i + 1] = (fwd[i] + w) * wall_damping
            bwd_next[i] = (bwd[i + 1] + w) * wall_damping

        # Lip boundary reflection (open end reflects pressure inverted).
        bwd_next[n_seg - 1] = lip_refl * fwd[n_seg - 1]

        # Turbulent constriction frication at narrowest tube section.
        if frication_amt > 1e-4:
            constr = max(0.0, min(1.0, (0.48 - min_area) / 0.42))
            f_inj = noise_fric[n] * frication_amt * (0.25 + 0.75 * constr) * amp * 0.35
            fwd_next[min_idx] += f_inj
            bwd_next[min_idx] -= f_inj

        # Advance tube state with soft safety limiter.
        for i in range(n_seg):
            fv = fwd_next[i]
            bv = bwd_next[i]
            if fv > 3.5:
                fv = 3.5
            elif fv < -3.5:
                fv = -3.5
            if bv > 3.5:
                bv = 3.5
            elif bv < -3.5:
                bv = -3.5
            fwd[i] = fv
            bwd[i] = bv

        # Lip radiation derivative.
        lip = fwd[n_seg - 1]
        rad = lip - 0.92 * lip_prev
        lip_prev = lip

        # DC blocker.
        dc_y = rad - dc_x + 0.997 * dc_y
        dc_x = rad
        out[n] = dc_y

    return out


def render(
    params: Dict[str, Any],
    sr: int,
    duration_sec: float,
    channels: int,
    seed: int,
    presets: Dict[str, Any] | None = None,
) -> np.ndarray:
    """Render biophysical glottal + aperiodic ventricular chaos + 1D Kelly-Lochbaum vocal tract."""
    del presets
    rng = np.random.default_rng(seed)
    frames_out = max(1, int(round(duration_sec * sr)))
    sr_int = sr * 2
    frames_int = frames_out * 2

    tract_length_cm = float(np.clip(params.get("tract_length_cm", 17.5), 6.0, 65.0))
    n_seg = int(np.clip(round(tract_length_cm * sr_int / 35000.0), 10, 168))

    t_norm = np.linspace(0.0, 1.0, frames_int, dtype=np.float64)
    f0_arr = _eval_contour(params.get("f0_contour", [[0.0, 120.0], [1.0, 95.0]]), t_norm, 120.0)
    f0_scale = float(params.get("f0_scale", 1.0))
    f0_arr = np.clip(f0_arr * f0_scale, 22.0, 1800.0)

    amp_arr = _eval_contour(
        params.get("amp_contour", [[0.0, 0.0], [0.1, 1.0], [0.75, 0.85], [1.0, 0.0]]),
        t_norm,
        0.8,
    )
    amp_arr = np.clip(amp_arr, 0.0, 2.0)

    vibrato_hz = float(params.get("vibrato_hz", 4.5))
    vibrato_pct = float(params.get("vibrato_pct", 0.0))
    if vibrato_pct > 1e-3:
        t_s = np.arange(frames_int, dtype=np.float64) / sr_int
        f0_arr = f0_arr * (1.0 + (vibrato_pct * 0.01) * np.sin(2.0 * math.pi * vibrato_hz * t_s))

    # Slow + fast jitter buffers for organic cycle-to-cycle roughness.
    raw_slow = rng.standard_normal(frames_int)
    sos_slow = signal.butter(1, min(35.0, sr_int * 0.08) / (0.5 * sr_int), btype="lowpass", output="sos")
    jitter_slow = signal.sosfilt(sos_slow, raw_slow)
    jitter_slow /= float(np.std(jitter_slow)) + 1e-9
    jitter_fast = np.clip(rng.standard_normal(frames_int), -3.0, 3.0)

    # Aperiodic ventricular / false-fold chaos envelope (band-limited wandering around 16-36 Hz).
    v_rate = float(params.get("ventricular_rate_hz", params.get("growl_mod_hz", 24.0)))
    v_depth = float(params.get("ventricular_depth", params.get("growl_mod_depth", 0.35)))
    v_lo = max(6.0, min(v_rate * 0.52, sr_int * 0.05))
    v_hi = max(v_lo + 4.0, min(v_rate * 1.65, sr_int * 0.12))
    raw_v = rng.standard_normal(frames_int)
    sos_v = signal.butter(2, [v_lo / (0.5 * sr_int), v_hi / (0.5 * sr_int)], btype="bandpass", output="sos")
    v_band = signal.sosfilt(sos_v, raw_v)
    v_band /= float(np.std(v_band)) + 1e-9
    # Nonlinear trough shaping -> irregular throaty "그르르" flutter (values in [0, 1]).
    ventricular_env = 0.5 * (1.0 + np.tanh(v_band * 1.35))
    ventricular_env = ventricular_env ** 1.35

    # Slow random drift for inharmonic biphonation frequency ratio.
    sos_bp = signal.butter(1, min(8.0, sr_int * 0.02) / (0.5 * sr_int), btype="lowpass", output="sos")
    biph_drift = signal.sosfilt(sos_bp, rng.standard_normal(frames_int))
    biph_drift /= float(np.std(biph_drift)) + 1e-9
    biph_drift = np.clip(biph_drift, -1.0, 1.0)

    # Multiplicative glottal-flow rasp turbulence (resonates inside Kelly-Lochbaum tract!).
    sos_rasp = signal.butter(2, [min(120.0, sr_int * 0.05), min(2800.0, sr_int * 0.30)], btype="bandpass", fs=sr_int, output="sos")
    noise_rasp = signal.sosfilt(sos_rasp, rng.standard_normal(frames_int))
    noise_rasp /= float(np.std(noise_rasp)) + 1e-9

    # Cycle-synchronous turbulent aspiration noise.
    sos_asp = signal.butter(2, [min(260.0, sr_int * 0.08), min(3800.0, sr_int * 0.32)], btype="bandpass", fs=sr_int, output="sos")
    noise_asp = signal.sosfilt(sos_asp, rng.standard_normal(frames_int))
    noise_asp /= float(np.std(noise_asp)) + 1e-9

    # Constriction frication noise.
    sos_fric = signal.butter(2, [min(1200.0, sr_int * 0.14), min(6800.0, sr_int * 0.40)], btype="bandpass", fs=sr_int, output="sos")
    noise_fric = signal.sosfilt(sos_fric, rng.standard_normal(frames_int))
    noise_fric /= float(np.std(noise_fric)) + 1e-9

    areas_arr = _resample_areas(params.get("tract_keyframes", []), n_seg, frames_int)

    raw_int = _kl_vocal_synth(
        f0_arr=f0_arr,
        amp_arr=amp_arr,
        areas_arr=areas_arr,
        noise_asp=noise_asp,
        noise_fric=noise_fric,
        noise_rasp=noise_rasp,
        jitter_slow=jitter_slow,
        jitter_fast=jitter_fast,
        ventricular_env=ventricular_env,
        biph_drift=biph_drift,
        sr_int=sr_int,
        open_quotient=float(params.get("open_quotient", 0.68)),
        skew_tp=float(params.get("skew_tp", 0.72)),
        return_sharpness=float(params.get("return_sharpness", 0.95)),
        jitter_pct=float(params.get("jitter_pct", 8.0)),
        shimmer_pct=float(params.get("shimmer_pct", 12.0)),
        subharmonic_amt=float(np.clip(params.get("subharmonic_amt", 0.45), 0.0, 1.0)),
        ventricular_depth=v_depth,
        rasp_noise_amt=float(np.clip(params.get("rasp_noise_amt", 0.42), 0.0, 1.8)),
        biphonation_amt=float(np.clip(params.get("biphonation_amt", 0.18), 0.0, 0.85)),
        breathiness=float(params.get("breathiness", 0.35)),
        frication_amt=float(params.get("frication_amt", 0.22)),
        wall_damping=float(np.clip(params.get("wall_damping", 0.990), 0.96, 0.999)),
        glottal_refl=float(np.clip(params.get("glottal_refl", 0.72), 0.1, 0.95)),
        lip_refl=float(np.clip(params.get("lip_refl", -0.84), -0.96, -0.2)),
        voicing_drive=float(params.get("voicing_drive", 0.5)),
    )

    mono = signal.resample_poly(raw_int, 1, 2)
    if mono.shape[0] > frames_out:
        mono = mono[:frames_out]
    elif mono.shape[0] < frames_out:
        mono = np.pad(mono, (0, frames_out - mono.shape[0]))

    chest_mix = float(params.get("chest_mix", 0.0))
    if chest_mix > 1e-4:
        sos_chest = signal.butter(2, min(220.0, sr * 0.25) / (0.5 * sr), btype="lowpass", output="sos")
        chest = signal.sosfilt(sos_chest, mono)
        mono = mono + chest * chest_mix

    if channels == 2:
        out = np.empty((frames_out, 2), dtype=np.float32)
        out[:, 0] = mono.astype(np.float32)
        out[:, 1] = mono.astype(np.float32)
        return out
    return mono[:, np.newaxis].astype(np.float32)
