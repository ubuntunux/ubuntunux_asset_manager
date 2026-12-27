"""Core DSP, libsndfile I/O, LUFS mastering, loop folding, polishing, and validation helpers."""

from __future__ import annotations

import ctypes
import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

DEFAULT_SR = 44100

# libsndfile constants
_SFM_READ = 0x10
_SFM_WRITE = 0x20
_SF_FORMAT_WAV = 0x010000
_SF_FORMAT_OGG = 0x200000
_SF_FORMAT_PCM_16 = 0x0002
_SF_FORMAT_FLOAT = 0x0006
_SF_FORMAT_VORBIS = 0x0060
_SFC_SET_VBR_ENCODING_QUALITY = 0x1300


class _SF_INFO(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_longlong),
        ("samplerate", ctypes.c_int),
        ("channels", ctypes.c_int),
        ("format", ctypes.c_int),
        ("sections", ctypes.c_int),
        ("seekable", ctypes.c_int),
    ]


_SNDFILE_LIB = None


def _get_sndfile():
    global _SNDFILE_LIB
    if _SNDFILE_LIB is None:
        lib = ctypes.CDLL("libsndfile.so.1")
        lib.sf_open.restype = ctypes.c_void_p
        lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_SF_INFO)]
        lib.sf_close.restype = ctypes.c_int
        lib.sf_close.argtypes = [ctypes.c_void_p]
        lib.sf_readf_float.restype = ctypes.c_longlong
        lib.sf_readf_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
        lib.sf_writef_float.restype = ctypes.c_longlong
        lib.sf_writef_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong]
        lib.sf_command.restype = ctypes.c_int
        lib.sf_command.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.sf_strerror.restype = ctypes.c_char_p
        lib.sf_strerror.argtypes = [ctypes.c_void_p]
        _SNDFILE_LIB = lib
    return _SNDFILE_LIB


@dataclass
class AudioStats:
    path: str
    sr: int
    channels: int
    frames: int
    duration_s: float
    peak: float
    peak_db: float
    rms_db: float
    lufs: float
    dc_offset: float
    seam_diff: float
    ok: bool
    issues: list[str] = field(default_factory=list)


def read_audio(path: str) -> tuple[np.ndarray, int]:
    """Read WAV/OGG/FLAC via libsndfile into float32 array shaped (frames, channels)."""
    lib = _get_sndfile()
    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Audio file not found: {abs_path}")

    info = _SF_INFO()
    handle = lib.sf_open(os.fsencode(abs_path), _SFM_READ, ctypes.byref(info))
    if not handle:
        err = lib.sf_strerror(None)
        raise RuntimeError(f"libsndfile failed to open {abs_path}: {err.decode('utf-8', 'replace') if err else 'unknown'}")

    try:
        frames = int(info.frames)
        channels = max(1, int(info.channels))
        sr = int(info.samplerate)
        if frames <= 0:
            chunks: list[np.ndarray] = []
            block = 16384
            buf = np.empty((block, channels), dtype=np.float32)
            while True:
                got = int(lib.sf_readf_float(handle, buf.ctypes.data_as(ctypes.c_void_p), block))
                if got <= 0:
                    break
                chunks.append(buf[:got].copy())
            if chunks:
                data = np.concatenate(chunks, axis=0)
            else:
                data = np.zeros((0, channels), dtype=np.float32)
        else:
            data = np.empty((frames, channels), dtype=np.float32)
            total_read = 0
            while total_read < frames:
                remaining = frames - total_read
                ptr = data[total_read:].ctypes.data_as(ctypes.c_void_p)
                got = int(lib.sf_readf_float(handle, ptr, remaining))
                if got <= 0:
                    break
                total_read += got
            if total_read < frames:
                data = data[:total_read]
        return np.ascontiguousarray(data, dtype=np.float32), sr
    finally:
        lib.sf_close(handle)


def write_audio(
    path: str,
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    ogg_quality: float = 0.75,
    wav_float: bool = False,
) -> None:
    """Atomically write float32 audio (frames, channels) to OGG Vorbis or WAV."""
    lib = _get_sndfile()
    abs_path = os.path.abspath(path)
    out_dir = os.path.dirname(abs_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.999, neginf=-0.999)
    arr = np.clip(arr, -0.999, 0.999)
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    frames, channels = arr.shape
    ext = os.path.splitext(abs_path)[1].lower()
    if ext == ".ogg":
        sf_fmt = _SF_FORMAT_OGG | _SF_FORMAT_VORBIS
    elif ext == ".wav":
        sf_fmt = _SF_FORMAT_WAV | (_SF_FORMAT_FLOAT if wav_float else _SF_FORMAT_PCM_16)
    else:
        raise ValueError(f"Unsupported output extension '{ext}' for {abs_path}")

    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_audio_", suffix=ext, dir=out_dir or ".")
    os.close(fd)
    try:
        info = _SF_INFO()
        info.frames = 0
        info.samplerate = int(sr)
        info.channels = int(channels)
        info.format = sf_fmt
        info.sections = 0
        info.seekable = 0

        handle = lib.sf_open(os.fsencode(tmp_path), _SFM_WRITE, ctypes.byref(info))
        if not handle:
            err = lib.sf_strerror(None)
            raise RuntimeError(f"libsndfile failed to open for write {tmp_path}: {err.decode('utf-8', 'replace') if err else 'unknown'}")

        try:
            if ext == ".ogg":
                q = ctypes.c_double(float(np.clip(ogg_quality, 0.0, 1.0)))
                lib.sf_command(handle, _SFC_SET_VBR_ENCODING_QUALITY, ctypes.byref(q), ctypes.sizeof(q))
            written = 0
            block = 32768
            while written < frames:
                end = min(frames, written + block)
                chunk = np.ascontiguousarray(arr[written:end], dtype=np.float32)
                n = int(lib.sf_writef_float(handle, chunk.ctypes.data_as(ctypes.c_void_p), end - written))
                if n <= 0:
                    raise RuntimeError(f"libsndfile write error on {tmp_path}")
                written += n
        finally:
            lib.sf_close(handle)

        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def ensure_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    """Convert (N,), (N,1), or (N,M) audio to requested channel count (1 or 2)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    cur = arr.shape[1]
    if cur == channels:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if channels == 1:
        mono = np.mean(arr, axis=1, keepdims=True)
        return np.ascontiguousarray(mono, dtype=np.float32)
    if channels == 2:
        if cur == 1:
            return np.ascontiguousarray(np.repeat(arr, 2, axis=1), dtype=np.float32)
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)
    raise ValueError(f"Unsupported channel conversion {cur} -> {channels}")


def make_seamless_loop(audio: np.ndarray, xfade_frames: int) -> np.ndarray:
    """Fold tail onto head with equal-power crossfade so loop seam wraps seamlessly."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    frames = arr.shape[0]
    if xfade_frames <= 1 or frames <= xfade_frames * 2:
        return np.ascontiguousarray(arr, dtype=np.float32)

    xf = int(xfade_frames)
    t = np.linspace(0.0, math.pi * 0.5, xf, endpoint=True, dtype=np.float64)
    fade_in = np.sin(t)[:, np.newaxis]
    fade_out = np.cos(t)[:, np.newaxis]

    body = arr[: frames - xf].astype(np.float64).copy()
    tail = arr[frames - xf :].astype(np.float64)
    body[:xf] = body[:xf] * fade_in + tail * fade_out
    return np.ascontiguousarray(body, dtype=np.float32)


def _k_weighting_sos(sr: int) -> np.ndarray:
    """Approximate ITU-R BS.1770-4 K-weighting (high-shelf +4 dB @ ~1.68 kHz + 38 Hz HPF)."""
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = math.pow(10.0, g_db / 20.0)
    vb = math.pow(vh, 0.4996667741545416)
    a0 = 1.0 + k / q + k * k
    b0 = (vh + vb * k / q + k * k) / a0
    b1 = 2.0 * (k * k - vh) / a0
    b2 = (vh - vb * k / q + k * k) / a0
    a1 = 2.0 * (k * k - 1.0) / a0
    a2 = (1.0 - k / q + k * k) / a0
    sos1 = np.array([[b0, b1, b2, 1.0, a1, a2]], dtype=np.float64)

    f_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k2 = math.tan(math.pi * f_hp / sr)
    denom = 1.0 + k2 / q_hp + k2 * k2
    sos2 = np.array(
        [[1.0 / denom, -2.0 / denom, 1.0 / denom, 1.0, 2.0 * (k2 * k2 - 1.0) / denom, (1.0 - k2 / q_hp + k2 * k2) / denom]],
        dtype=np.float64,
    )
    return np.vstack([sos1, sos2])


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness in LUFS (with short-clip fallback)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    frames, ch = arr.shape
    if frames == 0 or float(np.max(np.abs(arr))) < 1e-10:
        return -120.0

    sos = _k_weighting_sos(sr)
    try:
        weighted = signal.sosfilt(sos, arr, axis=0)
    except Exception:
        weighted = arr

    ch_weights = np.ones(ch, dtype=np.float64)
    block_n = int(round(sr * 0.400))
    hop_n = max(1, int(round(sr * 0.100)))

    if frames < block_n:
        ms = np.mean(weighted * weighted, axis=0)
        energy = float(np.sum(ms * ch_weights))
        if energy <= 1e-14:
            return -120.0
        return -0.691 + 10.0 * math.log10(energy)

    block_energies: list[float] = []
    for start in range(0, frames - block_n + 1, hop_n):
        seg = weighted[start : start + block_n]
        ms = np.mean(seg * seg, axis=0)
        block_energies.append(float(np.sum(ms * ch_weights)))
    if not block_energies:
        return -120.0

    energies = np.asarray(block_energies, dtype=np.float64)
    lufs_blocks = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-14))
    abs_mask = lufs_blocks > -70.0
    if not np.any(abs_mask):
        return -120.0

    abs_mean = float(np.mean(energies[abs_mask]))
    rel_thresh = -0.691 + 10.0 * math.log10(max(abs_mean, 1e-14)) - 10.0
    rel_mask = lufs_blocks > rel_thresh
    final_energies = energies[rel_mask] if np.any(rel_mask) else energies[abs_mask]
    return -0.691 + 10.0 * math.log10(max(float(np.mean(final_energies)), 1e-14))


def outdoor_space(audio: np.ndarray, sr: int = DEFAULT_SR, dist_m: float = 12.0, wet: float = 0.15) -> np.ndarray:
    """Apply subtle damped early reflections simulating open outdoor air."""
    wet = float(np.clip(wet, 0.0, 1.0))
    if wet <= 1e-4:
        return ensure_channels(audio, 2 if (audio.ndim == 2 and audio.shape[1] >= 2) else 1)

    stereo = ensure_channels(audio, 2).astype(np.float64)
    frames = stereo.shape[0]
    taps = [
        (int(sr * (0.011 + 0.0007 * dist_m)), 0.42, 0.16),
        (int(sr * (0.023 + 0.0011 * dist_m)), 0.20, 0.36),
        (int(sr * (0.041 + 0.0014 * dist_m)), 0.26, 0.22),
        (int(sr * (0.067 + 0.0018 * dist_m)), 0.14, 0.18),
    ]
    wet_sig = np.zeros_like(stereo)
    for delay, gl, gr in taps:
        if 0 < delay < frames:
            wet_sig[delay:, 0] += stereo[:-delay, 0] * gl + stereo[:-delay, 1] * (gl * 0.25)
            wet_sig[delay:, 1] += stereo[:-delay, 1] * gr + stereo[:-delay, 0] * (gr * 0.25)

    sos = signal.butter(2, min(2800.0, sr * 0.42) / (sr * 0.5), btype="low", output="sos")
    wet_sig = signal.sosfilt(sos, wet_sig, axis=0)
    out = stereo * (1.0 - wet * 0.45) + wet_sig * wet
    return np.ascontiguousarray(out, dtype=np.float32)


def master_audio_lufs(
    audio: np.ndarray,
    sr: int,
    target_lufs: float,
    peak_ceiling_db: float = -1.0,
    is_loop: bool = False,
) -> np.ndarray:
    """DC-block, normalize to target LUFS, soft-limit smoothly to peak ceiling, and edge-taper one-shots."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.shape[0] == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    arr = arr - np.mean(arr, axis=0, keepdims=True)
    if arr.shape[0] > 64 and not is_loop:
        sos_dc = signal.butter(1, 22.0 / (sr * 0.5), btype="high", output="sos")
        arr = signal.sosfilt(sos_dc, arr, axis=0)

    if not is_loop and arr.shape[0] > 32:
        fi = min(int(round(sr * 0.002)), arr.shape[0] // 8)
        fo = min(int(round(sr * 0.005)), arr.shape[0] // 6)
        if fi > 1:
            arr[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float64)[:, np.newaxis]
        if fo > 1:
            arr[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float64)[:, np.newaxis]

    cur_lufs = measure_lufs(arr, sr)
    ceiling = math.pow(10.0, peak_ceiling_db / 20.0)
    if cur_lufs > -100.0:
        gain_db = float(np.clip(target_lufs - cur_lufs, -30.0, 24.0))
        arr = arr * math.pow(10.0, gain_db / 20.0)

    peak = float(np.max(np.abs(arr)))
    if peak > ceiling * 0.82:
        arr = ceiling * np.tanh(arr / max(ceiling, 1e-6))
    peak2 = float(np.max(np.abs(arr)))
    if peak2 > ceiling:
        arr = arr * (ceiling / max(peak2, 1e-9))

    if is_loop and arr.shape[0] > 64:
        arr = arr - np.mean(arr, axis=0, keepdims=True)
        seam_n = min(64, arr.shape[0] // 16)
        diff = arr[0] - arr[-1]
        ramp = np.linspace(0.0, 1.0, seam_n, dtype=np.float64)[:, np.newaxis]
        arr[-seam_n:] += diff * ramp

    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_audio_file(path: str, is_loop: bool = False) -> AudioStats:
    """Re-read encoded audio file and verify format, levels, DC offset, and loop seam."""
    data, sr = read_audio(path)
    frames, ch = data.shape
    dur_s = frames / max(1, sr)
    issues: list[str] = []

    if frames == 0 or not np.all(np.isfinite(data)):
        return AudioStats(
            path=path,
            sr=sr,
            channels=ch,
            frames=frames,
            duration_s=dur_s,
            peak=0.0,
            peak_db=-120.0,
            rms_db=-120.0,
            lufs=-120.0,
            dc_offset=0.0,
            seam_diff=0.0,
            ok=False,
            issues=["non_finite_or_empty"],
        )

    d64 = data.astype(np.float64)
    mono = np.mean(d64, axis=1) if ch > 1 else d64[:, 0]
    peak = float(np.max(np.abs(d64)))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    rms = math.sqrt(float(np.mean(mono * mono)) + 1e-18)
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    lufs = measure_lufs(d64, sr)
    dc = float(np.max(np.abs(np.mean(d64, axis=0))))
    seam = float(np.max(np.abs(d64[0] - d64[-1]))) if frames > 1 else 0.0

    if peak < 0.01 or rms_db < -55.0:
        issues.append("silent")
    if peak > 0.995:
        issues.append("clipping")
    if dc > 0.02:
        issues.append("dc_offset")
    if is_loop and seam > 0.05:
        issues.append(f"loop_seam({seam:.4f})")

    return AudioStats(
        path=path,
        sr=sr,
        channels=ch,
        frames=frames,
        duration_s=dur_s,
        peak=peak,
        peak_db=peak_db,
        rms_db=rms_db,
        lufs=lufs,
        dc_offset=dc,
        seam_diff=seam,
        ok=len(issues) == 0,
        issues=issues,
    )


def polish_audio(
    audio: np.ndarray,
    sr: int,
    is_loop: bool = False,
    xfade_sec: float = 0.0,
    space_wet: float = 0.0,
    space_dist: float = 12.0,
    peak_ceiling_db: float = -1.0,
) -> np.ndarray:
    """Level-preserving Stage 4a polish (no LUFS gain shift; Rust cook-audio owns final LUFS/OGG)."""
    arr = ensure_channels(audio, 2)
    if is_loop and xfade_sec > 0.0:
        arr = make_seamless_loop(arr, int(round(sr * xfade_sec)))
    if space_wet > 0.0:
        arr = outdoor_space(arr, sr=sr, dist_m=space_dist, wet=space_wet)
        arr = ensure_channels(arr, 2)

    d64 = arr.astype(np.float64)
    if d64.shape[0] == 0:
        return np.ascontiguousarray(d64, dtype=np.float32)

    d64 = d64 - np.mean(d64, axis=0, keepdims=True)
    if d64.shape[0] > 64 and not is_loop:
        sos_dc = signal.butter(1, 22.0 / (sr * 0.5), btype="high", output="sos")
        d64 = signal.sosfilt(sos_dc, d64, axis=0)

    if not is_loop and d64.shape[0] > 32:
        fi = min(int(round(sr * 0.002)), d64.shape[0] // 8)
        fo = min(int(round(sr * 0.005)), d64.shape[0] // 6)
        if fi > 1:
            d64[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float64)[:, np.newaxis]
        if fo > 1:
            d64[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float64)[:, np.newaxis]

    ceiling = math.pow(10.0, peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(d64)))
    if peak > ceiling * 0.82:
        d64 = ceiling * np.tanh(d64 / max(ceiling, 1e-6))
    peak2 = float(np.max(np.abs(d64)))
    if peak2 > ceiling:
        d64 = d64 * (ceiling / max(peak2, 1e-9))

    if is_loop and d64.shape[0] > 64:
        d64 = d64 - np.mean(d64, axis=0, keepdims=True)
        seam_n = min(64, d64.shape[0] // 16)
        diff = d64[0] - d64[-1]
        ramp = np.linspace(0.0, 1.0, seam_n, dtype=np.float64)[:, np.newaxis]
        d64[-seam_n:] += diff * ramp

    return np.ascontiguousarray(d64, dtype=np.float32)
