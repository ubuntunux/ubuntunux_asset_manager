"""Unit tests for `tools/audio/{dsp_core,sc_pipeline}.py` (no sclang required)."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import unittest

import numpy as np

from dsp_core import (
    DEFAULT_SR,
    make_seamless_loop,
    master_audio_lufs,
    measure_lufs,
    polish_audio,
    write_audio,
)
from sc_pipeline import critique_audio


class AudioDspTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="ubx_audio_dsp_test_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lufs_is_finite_and_monotonic(self) -> None:
        t = np.arange(DEFAULT_SR, dtype=np.float64) / DEFAULT_SR
        quiet = (0.05 * np.sin(2.0 * math.pi * 1000.0 * t))[:, np.newaxis]
        loud = (0.40 * np.sin(2.0 * math.pi * 1000.0 * t))[:, np.newaxis]
        l_quiet = measure_lufs(quiet, DEFAULT_SR)
        l_loud = measure_lufs(loud, DEFAULT_SR)
        self.assertTrue(math.isfinite(l_quiet) and math.isfinite(l_loud))
        self.assertGreater(l_loud, l_quiet)

    def test_master_audio_lufs_respects_peak_ceiling(self) -> None:
        t = np.arange(DEFAULT_SR, dtype=np.float64) / DEFAULT_SR
        sig = (0.8 * np.sin(2.0 * math.pi * 220.0 * t))[:, np.newaxis]
        mastered = master_audio_lufs(sig, DEFAULT_SR, target_lufs=-10.0, peak_ceiling_db=-1.0, is_loop=False)
        ceiling = math.pow(10.0, -1.0 / 20.0)
        self.assertLessEqual(float(np.max(np.abs(mastered))), ceiling + 1e-5)

    def test_make_seamless_loop_reduces_seam(self) -> None:
        t = np.arange(DEFAULT_SR * 2, dtype=np.float64) / DEFAULT_SR
        ramp = (0.5 * np.sin(2.0 * math.pi * 3.37 * t))[:, np.newaxis]
        raw_seam = float(np.max(np.abs(ramp[0] - ramp[-1])))
        looped = make_seamless_loop(ramp, DEFAULT_SR // 4)
        new_seam = float(np.max(np.abs(looped[0] - looped[-1])))
        self.assertLess(new_seam, raw_seam)

    def test_polish_audio_preserves_level(self) -> None:
        rng = np.random.default_rng(7)
        sig = (rng.normal(0.0, 0.08, (DEFAULT_SR, 2))).astype(np.float32)
        in_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(sig * sig))))
        pol = polish_audio(sig, DEFAULT_SR, is_loop=False, peak_ceiling_db=-1.0)
        out_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(pol * pol))))
        self.assertLess(abs(out_rms_db - in_rms_db), 1.0)

    def test_critique_detects_clipping_and_metallic_ringing(self) -> None:
        t = np.arange(DEFAULT_SR * 2, dtype=np.float64) / DEFAULT_SR
        # Clipped signal
        clipped = np.clip(1.8 * np.sin(2.0 * math.pi * 440.0 * t), -1.0, 1.0).astype(np.float32)
        clip_wav = os.path.join(self.tmp, "clip.wav")
        write_audio(clip_wav, clipped, sr=DEFAULT_SR, wav_float=True)
        rep_clip = critique_audio(clip_wav, category="sfx", allow_tonal=True)
        self.assertFalse(rep_clip.ok)
        self.assertIn("clipping", rep_clip.issues)

        # Narrowband ringing tone over soft pink-ish noise
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.02, t.shape)
        ring = 0.35 * np.sin(2.0 * math.pi * 2400.0 * t)
        ring_wav = os.path.join(self.tmp, "ring.wav")
        write_audio(ring_wav, (noise + ring).astype(np.float32), sr=DEFAULT_SR, wav_float=True)
        rep_ring = critique_audio(ring_wav, category="sfx", allow_tonal=False)
        self.assertFalse(rep_ring.ok)
        self.assertIn("metallic_ringing", rep_ring.issues)


if __name__ == "__main__":
    unittest.main()
