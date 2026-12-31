"""GPU-accelerated perceptual audio evaluation: auraloss MR-STFT/Mel + Contrastive CLAP."""

from __future__ import annotations

import hashlib
import math
import sys
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import signal

DEFAULT_NEGATIVE_PROMPTS: List[str] = [
    "8-bit chiptune video game synthesizer",
    "harsh digital white noise static",
    "piercing metallic ringing sine wave beep",
    "buzzing robotic square wave tone",
]

DEFAULT_CLAP_MODEL_ID = "laion/larger_clap_general"


def _to_mono_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    return arr.ravel()


def _rms_norm(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9
    if rms < 1e-6:
        return x.copy()
    return (x / rms * 0.1).astype(np.float32)


def _resample_to_48k(mono: np.ndarray, sr: int) -> np.ndarray:
    if sr == 48000 or mono.size < 8:
        return mono.astype(np.float32)
    g = math.gcd(int(sr), 48000)
    return signal.resample_poly(mono.astype(np.float32), 48000 // g, int(sr) // g).astype(np.float32)


def _hash_array(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


class GpuAudioEvaluator:
    """Lazy-loaded GPU evaluator combining auraloss MR-STFT/Mel and Contrastive CLAP."""

    def __init__(self, model_id: str = DEFAULT_CLAP_MODEL_ID, prefer_cuda: bool = True) -> None:
        self._model_id = model_id
        self._prefer_cuda = prefer_cuda
        self._torch: Any = None
        self._auraloss: Any = None
        self._clap_model: Any = None
        self._clap_processor: Any = None
        self._device: str = "cpu"
        self._torch_checked: bool = False
        self._clap_failed: bool = False
        self._clap_error: str = ""
        self._text_emb_cache: Dict[Tuple[str, ...], Any] = {}
        self._ref_emb_cache: Dict[str, Any] = {}

    def _ensure_torch(self) -> bool:
        if self._torch_checked:
            return self._torch is not None
        self._torch_checked = True
        try:
            import torch

            self._torch = torch
            self._device = "cuda" if (self._prefer_cuda and torch.cuda.is_available()) else "cpu"
        except Exception as exc:
            self._torch = None
            self._clap_error = f"torch unavailable: {exc}"
            return False
        try:
            import auraloss

            self._auraloss = auraloss
        except Exception:
            self._auraloss = None
        return True

    def _ensure_clap(self) -> bool:
        if self._clap_model is not None and self._clap_processor is not None:
            return True
        if self._clap_failed or not self._ensure_torch():
            return False
        try:
            from transformers import ClapModel, ClapProcessor

            self._clap_processor = ClapProcessor.from_pretrained(self._model_id)
            self._clap_model = ClapModel.from_pretrained(self._model_id).to(self._device)
            self._clap_model.eval()
            return True
        except Exception as exc:
            self._clap_failed = True
            self._clap_error = f"CLAP load failed: {exc}"
            print(f"[gpu_eval] {self._clap_error}", file=sys.stderr)
            return False

    def status(self) -> Dict[str, Any]:
        has_torch = self._ensure_torch()
        gpu_name = None
        if has_torch and self._device == "cuda":
            try:
                gpu_name = self._torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = None
        return {
            "torch_available": has_torch,
            "device": self._device,
            "gpu_name": gpu_name,
            "auraloss_available": self._auraloss is not None,
            "clap_loaded": self._clap_model is not None,
            "clap_model_id": self._model_id,
            "clap_error": self._clap_error or None,
        }

    def score_spectral_batch(
        self,
        ref_audio: np.ndarray,
        cand_audios: Sequence[np.ndarray],
        sr: int,
    ) -> List[float]:
        """Compute perceptual Multi-Resolution STFT + Mel distance (lower is better)."""
        if not cand_audios:
            return []
        ref_m = _rms_norm(_to_mono_f32(ref_audio))
        cands_m = [_rms_norm(_to_mono_f32(c)) for c in cand_audios]
        min_len = min([ref_m.size] + [c.size for c in cands_m])
        if min_len < 64:
            return [20.0] * len(cands_m)

        if self._ensure_torch() and self._auraloss is not None:
            torch = self._torch
            ffts = [f for f in (256, 512, 1024, 2048) if f <= min_len]
            if not ffts:
                ffts = [min_len]
            hops = [max(16, f // 4) for f in ffts]
            try:
                loss_fn = self._auraloss.freq.MultiResolutionSTFTLoss(
                    fft_sizes=ffts,
                    hop_sizes=hops,
                    win_lengths=ffts,
                    scale="mel",
                    n_bins=64,
                    sample_rate=int(sr),
                    perceptual_weighting=True,
                    device=self._device,
                )
            except Exception:
                loss_fn = self._auraloss.freq.MultiResolutionSTFTLoss(
                    fft_sizes=ffts,
                    hop_sizes=hops,
                    win_lengths=ffts,
                    sample_rate=int(sr),
                    perceptual_weighting=True,
                    device=self._device,
                )
            losses: List[float] = []
            ref_t = torch.from_numpy(ref_m[:min_len]).to(self._device).view(1, 1, -1)
            with torch.no_grad():
                for c in cands_m:
                    cand_t = torch.from_numpy(c[:min_len]).to(self._device).view(1, 1, -1)
                    val = float(loss_fn(cand_t, ref_t).detach().cpu().item())
                    losses.append(val if math.isfinite(val) else 20.0)
            return losses

        # CPU fallback via existing mastering.compare_arrays.
        from .mastering import compare_arrays

        out: List[float] = []
        for c in cands_m:
            m = compare_arrays(ref_m[:min_len], sr, c[:min_len], sr)
            out.append(float(m["mel_l1_db"]) * 0.2 + float(m["stft_l1_db"]) * 0.05)
        return out

    def _encode_texts(self, texts: Sequence[str]) -> Any:
        key = tuple(t.strip() for t in texts if t.strip())
        if key in self._text_emb_cache:
            return self._text_emb_cache[key]
        torch = self._torch
        inputs = self._clap_processor(text=list(key), return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = self._clap_model.get_text_features(**inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
        self._text_emb_cache[key] = feat
        return feat

    def _encode_audios(self, monos_48k: Sequence[np.ndarray]) -> Any:
        torch = self._torch
        try:
            inputs = self._clap_processor(
                audio=[m for m in monos_48k],
                sampling_rate=48000,
                return_tensors="pt",
            )
        except TypeError:
            inputs = self._clap_processor(
                audios=[m for m in monos_48k],
                sampling_rate=48000,
                return_tensors="pt",
            )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            feat = self._clap_model.get_audio_features(**inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
        return feat

    def score_clap_batch(
        self,
        cand_audios: Sequence[np.ndarray],
        sr: int,
        positive_prompts: Sequence[str] | None = None,
        negative_prompts: Sequence[str] | None = None,
        ref_audio: np.ndarray | None = None,
        neg_weight: float = 0.7,
    ) -> List[Dict[str, float | None]]:
        """Compute batched Contrastive CLAP similarities against text prompts and/or reference audio."""
        n = len(cand_audios)
        if n == 0:
            return []
        if not positive_prompts and ref_audio is None:
            return [
                {"pos_sim": None, "neg_sim": None, "contrastive_sim": None, "ref_audio_sim": None}
                for _ in range(n)
            ]
        if not self._ensure_clap():
            return [
                {"pos_sim": None, "neg_sim": None, "contrastive_sim": None, "ref_audio_sim": None}
                for _ in range(n)
            ]

        torch = self._torch
        monos_48k = [_resample_to_48k(_rms_norm(_to_mono_f32(c)), sr) for c in cand_audios]
        audio_embs = self._encode_audios(monos_48k)

        pos_sims: np.ndarray | None = None
        neg_sims: np.ndarray | None = None
        ref_sims: np.ndarray | None = None

        if positive_prompts:
            clean_pos = [p for p in positive_prompts if p.strip()]
            if clean_pos:
                pos_embs = self._encode_texts(clean_pos)
                pos_sims = (audio_embs @ pos_embs.T).mean(dim=-1).detach().cpu().numpy()

        eff_neg = list(negative_prompts) if negative_prompts is not None else list(DEFAULT_NEGATIVE_PROMPTS)
        eff_neg = [p for p in eff_neg if p.strip()]
        if eff_neg and pos_sims is not None:
            neg_embs = self._encode_texts(eff_neg)
            neg_sims = (audio_embs @ neg_embs.T).mean(dim=-1).detach().cpu().numpy()

        if ref_audio is not None:
            ref_48k = _resample_to_48k(_rms_norm(_to_mono_f32(ref_audio)), sr)
            rkey = _hash_array(ref_48k)
            if rkey not in self._ref_emb_cache:
                self._ref_emb_cache[rkey] = self._encode_audios([ref_48k])
            ref_emb = self._ref_emb_cache[rkey]
            ref_sims = (audio_embs @ ref_emb.T).squeeze(-1).detach().cpu().numpy()

        results: List[Dict[str, float | None]] = []
        for i in range(n):
            p_val = float(pos_sims[i]) if pos_sims is not None else None
            n_val = float(neg_sims[i]) if neg_sims is not None else None
            r_val = float(ref_sims[i]) if ref_sims is not None else None
            c_val: float | None = None
            if p_val is not None:
                c_val = p_val - (neg_weight * n_val if n_val is not None else 0.0)
            elif r_val is not None and n_val is not None:
                c_val = r_val - neg_weight * n_val
            elif r_val is not None:
                c_val = r_val
            results.append(
                {
                    "pos_sim": round(p_val, 4) if p_val is not None else None,
                    "neg_sim": round(n_val, 4) if n_val is not None else None,
                    "contrastive_sim": round(c_val, 4) if c_val is not None else None,
                    "ref_audio_sim": round(r_val, 4) if r_val is not None else None,
                }
            )
        return results

    def evaluate_candidates(
        self,
        cand_audios: Sequence[np.ndarray],
        sr: int,
        category: str = "sfx",
        audit_profile: str | None = None,
        ref_audio: np.ndarray | None = None,
        positive_prompts: Sequence[str] | None = None,
        negative_prompts: Sequence[str] | None = None,
        use_gpu: bool = True,
    ) -> List[Dict[str, Any]]:
        """Score a batch of candidates via Hard Acoustic Gate + auraloss + Contrastive CLAP."""
        from .mastering import _measure_periodicity, _envelope_mod_stats, compare_arrays, measure_lufs

        n = len(cand_audios)
        if n == 0:
            return []

        mr_losses: List[float | None] = [None] * n
        env_corrs: List[float | None] = [None] * n
        clap_scores: List[Dict[str, float | None]] = [
            {"pos_sim": None, "neg_sim": None, "contrastive_sim": None, "ref_audio_sim": None}
            for _ in range(n)
        ]

        if ref_audio is not None:
            ref_m = _to_mono_f32(ref_audio)
            if use_gpu:
                mr_losses = [round(v, 4) for v in self.score_spectral_batch(ref_m, cand_audios, sr)]
            for i, c in enumerate(cand_audios):
                cm = _to_mono_f32(c)
                comp = compare_arrays(ref_m, sr, cm, sr)
                env_corrs[i] = float(comp["env_corr"])
                if mr_losses[i] is None:
                    mr_losses[i] = round(float(comp["mel_l1_db"]) * 0.2 + float(comp["stft_l1_db"]) * 0.05, 4)

        if use_gpu and (positive_prompts or ref_audio is not None):
            clap_scores = self.score_clap_batch(
                cand_audios,
                sr,
                positive_prompts=positive_prompts,
                negative_prompts=negative_prompts,
                ref_audio=ref_audio,
            )

        results: List[Dict[str, Any]] = []
        for i, raw in enumerate(cand_audios):
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            mono = np.mean(arr, axis=1)
            issues: List[str] = []
            penalty = 0.0

            if mono.size == 0 or not np.all(np.isfinite(arr)):
                results.append(
                    {
                        "score": 0.0,
                        "ok": False,
                        "issues": ["non_finite"],
                        "mr_stft_loss": mr_losses[i],
                        "clap_pos": None,
                        "clap_neg": None,
                        "clap_contrastive": None,
                        "clap_ref": None,
                        "centroid_hz": 0.0,
                        "periodicity": 0.0,
                        "lufs": -70.0,
                        "peak_db": -120.0,
                    }
                )
                continue

            peak = float(np.max(np.abs(arr)))
            peak_db = 20.0 * math.log10(max(peak, 1e-9))
            rms = float(np.sqrt(np.mean(mono * mono)))
            dc = float(np.max(np.abs(np.mean(arr, axis=0))))
            lufs = measure_lufs(arr, sr)
            per = _measure_periodicity(mono, sr, 50.0, 400.0)

            win = np.hanning(min(mono.size, 32768))
            seg = mono[: win.size] * win
            spec = np.abs(np.fft.rfft(seg)) ** 2
            freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
            cen = float(np.sum(freqs * spec) / (np.sum(spec) + 1e-18))

            # Hard acoustic defects gate.
            if peak < 0.01 or rms < 1e-4:
                issues.append("silent")
                penalty += 60.0
            if peak > 0.995:
                issues.append("clipping")
                penalty += 30.0
            if dc > 0.025:
                issues.append("dc_offset")
                penalty += 15.0

            if audit_profile == "vocal_growl" or category == "creature":
                if per > 0.72:
                    issues.append("too_buzzy_periodic")
                    penalty += 22.0 * (per - 0.65) / 0.35
                if cen > 1800.0:
                    issues.append("too_bright_hissy")
                    penalty += min(20.0, (cen - 1800.0) / 250.0)
                _, full_depth = _envelope_mod_stats(mono, sr, 80.0, 4000.0)
                if full_depth < 0.42:
                    issues.append("flat_unphrased")
                    penalty += 10.0
            elif audit_profile == "fire":
                lm_hz, lm_depth = _envelope_mod_stats(mono, sr, 40.0, 200.0)
                _, hm_depth = _envelope_mod_stats(mono, sr, 1000.0, 6000.0)
                if 3.0 <= lm_hz <= 15.0 and lm_depth > 0.45:
                    issues.append("wind_buffeting")
                    penalty += 22.0
                if hm_depth < 0.55:
                    issues.append("flat_crackle_texture")
                    penalty += 12.0

            # Start from neutral quality baseline and blend available objectives.
            score = 60.0
            clap = clap_scores[i]
            if mr_losses[i] is not None:
                # Lower auraloss is better (typical good range 0.5..3.5).
                spec_pts = max(0.0, 35.0 - float(mr_losses[i]) * 7.5)
                score = 45.0 + spec_pts
                if env_corrs[i] is not None:
                    score += max(-8.0, min(12.0, float(env_corrs[i]) * 12.0))
            if clap["contrastive_sim"] is not None:
                # Contrastive CLAP typically lies in [-0.2, +0.6].
                score += float(np.clip(clap["contrastive_sim"] * 55.0, -25.0, 35.0))
            if clap["ref_audio_sim"] is not None:
                score += float(np.clip(clap["ref_audio_sim"] * 25.0, -10.0, 20.0))

            final_score = float(np.clip(score - penalty, 0.0, 100.0))
            results.append(
                {
                    "score": round(final_score, 2),
                    "ok": len(issues) == 0,
                    "issues": issues,
                    "mr_stft_loss": mr_losses[i],
                    "env_corr": round(env_corrs[i], 3) if env_corrs[i] is not None else None,
                    "clap_pos": clap["pos_sim"],
                    "clap_neg": clap["neg_sim"],
                    "clap_contrastive": clap["contrastive_sim"],
                    "clap_ref": clap["ref_audio_sim"],
                    "centroid_hz": round(cen, 1),
                    "periodicity": round(per, 3),
                    "lufs": round(lufs, 2),
                    "peak_db": round(peak_db, 2),
                }
            )
        return results


_EVALUATOR_SINGLETON: GpuAudioEvaluator | None = None


def get_gpu_evaluator(prefer_cuda: bool = True) -> GpuAudioEvaluator:
    global _EVALUATOR_SINGLETON
    if _EVALUATOR_SINGLETON is None:
        _EVALUATOR_SINGLETON = GpuAudioEvaluator(prefer_cuda=prefer_cuda)
    return _EVALUATOR_SINGLETON
