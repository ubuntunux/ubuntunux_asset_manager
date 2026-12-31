"""Native libsndfile.so.1 ctypes I/O supporting OGG/Vorbis, WAV, FLAC, and AIFF."""

from __future__ import annotations

import ctypes
import os
from typing import Tuple

import numpy as np

SFM_READ = 0x10
SFM_WRITE = 0x20

SF_FORMAT_WAV = 0x010000
SF_FORMAT_OGG = 0x200000
SF_FORMAT_FLOAT = 0x0006
SF_FORMAT_VORBIS = 0x0060

SFC_SET_VBR_ENCODING_QUALITY = 0x1301
SFC_SET_CLIPPING = 0x10C0


class _SFInfo(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_int64),
        ("samplerate", ctypes.c_int),
        ("channels", ctypes.c_int),
        ("format", ctypes.c_int),
        ("sections", ctypes.c_int),
        ("seekable", ctypes.c_int),
    ]


def _load_libsndfile() -> ctypes.CDLL:
    lib = ctypes.CDLL("libsndfile.so.1")
    lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_SFInfo)]
    lib.sf_open.restype = ctypes.c_void_p

    lib.sf_close.argtypes = [ctypes.c_void_p]
    lib.sf_close.restype = ctypes.c_int

    lib.sf_readf_float.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    lib.sf_readf_float.restype = ctypes.c_int64

    lib.sf_writef_float.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    lib.sf_writef_float.restype = ctypes.c_int64

    lib.sf_command.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.sf_command.restype = ctypes.c_int

    lib.sf_strerror.argtypes = [ctypes.c_void_p]
    lib.sf_strerror.restype = ctypes.c_char_p

    lib.sf_format_check.argtypes = [ctypes.POINTER(_SFInfo)]
    lib.sf_format_check.restype = ctypes.c_int
    return lib


_LIB = _load_libsndfile()


def _last_error(handle: int | None) -> str:
    msg = _LIB.sf_strerror(handle)
    if msg:
        return msg.decode("utf-8", errors="replace")
    return "unknown libsndfile error"


def read_audio(path: str) -> Tuple[np.ndarray, int]:
    """Read an audio file (.ogg, .wav, .flac, .aiff) as float32 array (frames, channels)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")

    info = _SFInfo()
    handle = _LIB.sf_open(os.fsencode(path), SFM_READ, ctypes.byref(info))
    if not handle:
        raise RuntimeError(f"Failed to open audio '{path}': {_last_error(None)}")

    try:
        sr = int(info.samplerate)
        channels = int(info.channels)
        frames = int(info.frames)
        if sr <= 0 or channels <= 0:
            raise RuntimeError(f"Invalid audio header in '{path}': sr={sr}, ch={channels}")

        if frames > 0:
            buf = np.empty((frames, channels), dtype=np.float32)
            read_count = _LIB.sf_readf_float(
                handle,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                frames,
            )
            if read_count < frames:
                buf = buf[: max(0, int(read_count))].copy()
            return buf, sr

        # Streaming fallback if container reports unknown length.
        chunks = []
        chunk_frames = 16384
        tmp = np.empty((chunk_frames, channels), dtype=np.float32)
        while True:
            got = _LIB.sf_readf_float(
                handle,
                tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                chunk_frames,
            )
            if got <= 0:
                break
            chunks.append(tmp[: int(got)].copy())
        if not chunks:
            return np.zeros((0, channels), dtype=np.float32), sr
        return np.concatenate(chunks, axis=0), sr
    finally:
        _LIB.sf_close(handle)


def write_audio(
    path: str,
    audio: np.ndarray,
    sr: int,
    ogg_quality: float = 0.8,
) -> None:
    """Atomically write float32 audio (frames, channels) to .ogg (Vorbis) or .wav (float32)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Audio buffer contains NaN or Inf values before writing '{path}'")

    arr = np.ascontiguousarray(arr, dtype=np.float32)
    frames, channels = arr.shape
    if frames == 0:
        raise ValueError(f"Refusing to write empty audio file '{path}'")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".ogg":
        fmt = SF_FORMAT_OGG | SF_FORMAT_VORBIS
    elif ext == ".wav":
        fmt = SF_FORMAT_WAV | SF_FORMAT_FLOAT
    else:
        raise ValueError(f"Unsupported output format '{ext}' (expected .ogg or .wav)")

    info = _SFInfo(
        frames=0,
        samplerate=int(sr),
        channels=int(channels),
        format=fmt,
        sections=0,
        seekable=0,
    )
    if not _LIB.sf_format_check(ctypes.byref(info)):
        raise RuntimeError(
            f"libsndfile rejected format for '{path}': sr={sr}, ch={channels}, fmt=0x{fmt:x}"
        )

    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(path)
    tmp_path = os.path.join(out_dir, f".{base}.{os.getpid()}.tmp{ext}")

    handle = _LIB.sf_open(os.fsencode(tmp_path), SFM_WRITE, ctypes.byref(info))
    if not handle:
        raise RuntimeError(f"Failed to create '{tmp_path}': {_last_error(None)}")

    wrote = 0
    try:
        if ext == ".ogg":
            q_val = ctypes.c_double(float(np.clip(ogg_quality, 0.0, 1.0)))
            _LIB.sf_command(
                handle,
                SFC_SET_VBR_ENCODING_QUALITY,
                ctypes.byref(q_val),
                ctypes.sizeof(q_val),
            )
            _LIB.sf_command(handle, SFC_SET_CLIPPING, None, 1)

        chunk_frames = 16384
        for start in range(0, frames, chunk_frames):
            part = np.ascontiguousarray(arr[start : start + chunk_frames], dtype=np.float32)
            n = int(
                _LIB.sf_writef_float(
                    handle,
                    part.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    part.shape[0],
                )
            )
            wrote += n
            if n != part.shape[0]:
                raise RuntimeError(
                    f"Short write to '{tmp_path}': wrote {wrote}/{frames} frames ({_last_error(handle)})"
                )
    except Exception:
        _LIB.sf_close(handle)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    close_rc = _LIB.sf_close(handle)
    if close_rc != 0:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(f"Failed to finalize '{tmp_path}': rc={close_rc}")

    os.replace(tmp_path, path)
