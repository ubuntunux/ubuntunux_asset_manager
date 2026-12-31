"""Diagnostic 4-panel spectrogram PNG and multi-candidate comparison grid generators."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_ogg import read_audio
from .mastering import BAND_EDGES, _log_mel_matrix

_BAND_LABELS = [name.replace("_db", "") for name, _, _ in BAND_EDGES]


def _load_audio_input(audio_or_path: np.ndarray | str, sr: int | None) -> Tuple[np.ndarray, int]:
    if isinstance(audio_or_path, str):
        data, file_sr = read_audio(audio_or_path)
        return data.astype(np.float64), int(file_sr)
    arr = np.asarray(audio_or_path, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if sr is None or sr <= 0:
        raise ValueError("Sample rate `sr` is required when passing a numpy array")
    return arr, int(sr)


def _compute_band_rel_db(mono: np.ndarray, sr: int) -> Dict[str, float]:
    out = {name: -60.0 for name, _, _ in BAND_EDGES}
    if mono.size < 32:
        return out
    win = np.hanning(min(mono.size, 65536))
    seg = mono[: win.size] * win
    psd = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
    tot = float(np.sum(psd)) + 1e-18
    for name, lo, hi in BAND_EDGES:
        mask = (freqs >= lo) & (freqs < min(hi, sr * 0.49))
        if np.any(mask):
            out[name] = float(10.0 * math.log10(max(float(np.sum(psd[mask])) / tot, 1e-8)))
    return out


def _rms_envelope_db(mono: np.ndarray, sr: int, block_ms: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    block = max(16, int(round(sr * block_ms * 1e-3)))
    if mono.size < block:
        val = 20.0 * math.log10(max(float(np.sqrt(np.mean(mono * mono))), 1e-6))
        return np.array([0.0]), np.array([val])
    n = mono.size // block
    blocks = mono[: n * block].reshape(n, block)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-18)
    times = (np.arange(n) + 0.5) * (block / sr)
    return times, 20.0 * np.log10(np.maximum(rms, 1e-6))


def save_diagnostic_png(
    audio_or_path: np.ndarray | str,
    out_png: str,
    sr: int | None = None,
    report: Dict[str, Any] | None = None,
    ref_path: str | None = None,
    title: str | None = None,
) -> str:
    """Render a 2x2 diagnostic figure: Waveform, RMS Env, Log-Mel Spectrogram, Band Balance."""
    data, eff_sr = _load_audio_input(audio_or_path, sr)
    mono = np.mean(data, axis=1) if data.shape[1] > 1 else data[:, 0]
    dur = mono.size / max(1, eff_sr)
    t = np.linspace(0.0, dur, max(1, mono.size), endpoint=False)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=110)
    fig.patch.set_facecolor("#14171c")

    for ax in axes.ravel():
        ax.set_facecolor("#1c2129")
        ax.tick_params(colors="#cdd4df", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#394250")
        ax.xaxis.label.set_color("#cdd4df")
        ax.yaxis.label.set_color("#cdd4df")
        ax.title.set_color("#eef2f8")

    # Panel 1: Waveform
    ax_w = axes[0, 0]
    step = max(1, mono.size // 4000)
    if data.shape[1] >= 2:
        ax_w.plot(t[::step], data[::step, 0], color="#4ea8de", lw=0.75, alpha=0.85, label="L")
        ax_w.plot(t[::step], data[::step, 1], color="#f4a261", lw=0.75, alpha=0.65, label="R")
        ax_w.legend(loc="upper right", fontsize=8, facecolor="#1c2129", edgecolor="#394250", labelcolor="#eef2f8")
    else:
        ax_w.plot(t[::step], mono[::step], color="#4ea8de", lw=0.8)
    ax_w.axhline(0.99, color="#e63946", ls="--", lw=0.8, alpha=0.6)
    ax_w.axhline(-0.99, color="#e63946", ls="--", lw=0.8, alpha=0.6)
    ax_w.set_ylim(-1.08, 1.08)
    ax_w.set_title("Waveform (Amplitude vs Time)")
    ax_w.set_xlabel("Time (s)")
    ax_w.set_ylabel("Sample")
    ax_w.grid(color="#2a313c", lw=0.5)

    # Panel 2: RMS Envelope
    ax_e = axes[0, 1]
    env_t, env_db = _rms_envelope_db(mono, eff_sr, block_ms=20.0)
    ax_e.plot(env_t, env_db, color="#52b788", lw=1.6, label="Candidate RMS (20ms)")
    if report and "lufs" in report:
        ax_e.axhline(float(report["lufs"]), color="#ffd166", ls="--", lw=1.1, label=f"LUFS {report['lufs']:.1f}")
    ref_mono = None
    ref_sr = eff_sr
    if ref_path and os.path.isfile(ref_path):
        r_data, ref_sr = read_audio(ref_path)
        ref_mono = np.mean(r_data.astype(np.float64), axis=1) if r_data.shape[1] > 1 else r_data[:, 0].astype(np.float64)
        rt, r_env = _rms_envelope_db(ref_mono, ref_sr, block_ms=20.0)
        ax_e.plot(rt, r_env, color="#e76f51", lw=1.2, ls=":", alpha=0.9, label="Ref RMS")
    ax_e.set_ylim(-68, 2)
    ax_e.set_title("RMS Envelope & Loudness")
    ax_e.set_xlabel("Time (s)")
    ax_e.set_ylabel("Level (dB)")
    ax_e.legend(loc="lower right", fontsize=8, facecolor="#1c2129", edgecolor="#394250", labelcolor="#eef2f8")
    ax_e.grid(color="#2a313c", lw=0.5)

    # Panel 3: 64-band Log-Mel Spectrogram
    ax_s = axes[1, 0]
    n_fft = min(2048, max(256, 2 ** int(math.floor(math.log2(max(256, mono.size // 4))))))
    mel = _log_mel_matrix(mono, eff_sr, n_fft=n_fft, n_mels=64)
    vmax = float(np.max(mel)) if mel.size else 0.0
    vmin = max(-95.0, vmax - 75.0)
    im = ax_s.imshow(
        mel,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(dur, 1e-3), 0, 64],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    ax_s.set_title("Log-Mel Spectrogram (64 bands, 40 Hz - 12 kHz)")
    ax_s.set_xlabel("Time (s)")
    ax_s.set_ylabel("Mel Bin")
    cb = fig.colorbar(im, ax=ax_s, pad=0.02)
    cb.ax.tick_params(colors="#cdd4df", labelsize=8)
    cb.set_label("dB", color="#cdd4df", fontsize=8)

    # Panel 4: Band Energy Balance + Metrics Summary
    ax_b = axes[1, 1]
    bands = _compute_band_rel_db(mono, eff_sr)
    x = np.arange(len(_BAND_LABELS))
    vals = [bands[name] for name, _, _ in BAND_EDGES]
    width = 0.36 if ref_mono is not None else 0.58
    if ref_mono is not None:
        r_bands = _compute_band_rel_db(ref_mono, ref_sr)
        r_vals = [r_bands[name] for name, _, _ in BAND_EDGES]
        ax_b.bar(x - width / 2, vals, width=width, color="#4ea8de", label="Candidate")
        ax_b.bar(x + width / 2, r_vals, width=width, color="#e76f51", alpha=0.85, label="Reference")
        ax_b.legend(loc="upper right", fontsize=8, facecolor="#1c2129", edgecolor="#394250", labelcolor="#eef2f8")
    else:
        ax_b.bar(x, vals, width=width, color="#4ea8de")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(_BAND_LABELS)
    ax_b.set_ylim(-52, 2)
    ax_b.set_title("Relative Band Energy (dB)")
    ax_b.set_ylabel("dB vs Total Energy")
    ax_b.grid(axis="y", color="#2a313c", lw=0.5)

    if report:
        summary_parts: List[str] = []
        if "lufs" in report:
            summary_parts.append(f"LUFS: {report['lufs']:.1f}")
        if "peak_db" in report:
            summary_parts.append(f"Peak: {report['peak_db']:.1f} dB")
        cen = report.get("spectral_centroid_hz", report.get("centroid_hz"))
        if cen is not None:
            summary_parts.append(f"Centroid: {float(cen):.0f} Hz")
        if "periodicity" in report:
            summary_parts.append(f"Per: {report['periodicity']:.2f}")
        if "clap_contrastive" in report and report["clap_contrastive"] is not None:
            summary_parts.append(f"CLAP: {report['clap_contrastive']:+.3f}")
        if "score" in report and report["score"] is not None:
            summary_parts.append(f"Score: {report['score']:.1f}")
        issues = report.get("issues") or report.get("warnings") or []
        if issues:
            summary_parts.append("Flags: " + ", ".join(str(it) for it in issues[:4]))
        ax_b.text(
            0.02,
            0.04,
            " | ".join(summary_parts),
            transform=ax_b.transAxes,
            fontsize=8,
            color="#eef2f8",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f1216", edgecolor="#394250", alpha=0.88),
        )

    suptitle = title or (os.path.basename(audio_or_path) if isinstance(audio_or_path, str) else "Audio Diagnostic")
    fig.suptitle(suptitle, color="#eef2f8", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return os.path.abspath(out_png)


def save_comparison_grid_png(
    items: Sequence[Dict[str, Any]],
    out_png: str,
    max_items: int = 6,
    title: str = "Candidate Spectrogram Comparison",
) -> str:
    """Save a grid of Log-Mel spectrograms for the top candidates with score/param annotations."""
    shown = list(items[: max(1, int(max_items))])
    cols = min(3, len(shown))
    rows = max(1, int(math.ceil(len(shown) / cols)))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)

    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.6 * rows), dpi=110, squeeze=False)
    fig.patch.set_facecolor("#14171c")

    for idx, ax in enumerate(axes.ravel()):
        if idx >= len(shown):
            ax.axis("off")
            continue
        item = shown[idx]
        ax.set_facecolor("#1c2129")
        data, sr = _load_audio_input(item["wav_path"], item.get("sr"))
        mono = np.mean(data, axis=1) if data.shape[1] > 1 else data[:, 0]
        dur = mono.size / max(1, sr)
        n_fft = min(1024, max(256, 2 ** int(math.floor(math.log2(max(256, mono.size // 4))))))
        mel = _log_mel_matrix(mono, sr, n_fft=n_fft, n_mels=48)
        vmax = float(np.max(mel)) if mel.size else 0.0
        ax.imshow(
            mel,
            origin="lower",
            aspect="auto",
            extent=[0.0, max(dur, 1e-3), 0, 48],
            cmap="magma",
            vmin=max(-95.0, vmax - 72.0),
            vmax=vmax,
        )
        cid = item.get("id", idx)
        score = item.get("score")
        clap = item.get("clap_contrastive")
        header = f"#{cid}"
        if score is not None:
            header += f"  score={float(score):.1f}"
        if clap is not None:
            header += f"  clap={float(clap):+.2f}"
        flags = item.get("issues") or []
        if flags:
            header += f"  [{flags[0]}]"
        ax.set_title(header, color="#eef2f8", fontsize=9.5)
        ax.set_xlabel("Time (s)", color="#cdd4df", fontsize=8)
        ax.set_ylabel("Mel", color="#cdd4df", fontsize=8)
        ax.tick_params(colors="#cdd4df", labelsize=7.5)

    fig.suptitle(title, color="#eef2f8", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return os.path.abspath(out_png)
