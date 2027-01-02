"""Tier 2 — Local GPU vision critic (DINOv2 global + patch gap heatmap, CLIP zero-shot)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from PIL import Image


def render_gap_heatmap(base_img: Image.Image, sim_grid: np.ndarray) -> Image.Image:
    """Overlays amber-to-red spatial gap heatmap onto actual quarter-view (low sim = hot red)."""
    base = base_img.convert("RGB").resize((800, 450), Image.Resampling.BICUBIC)
    gap = np.clip((0.72 - sim_grid) / 0.42, 0.0, 1.0)
    gap_img = Image.fromarray((gap * 255).astype(np.uint8), mode="L").resize((800, 450), Image.Resampling.BICUBIC)
    g = np.asarray(gap_img, dtype=np.float32) / 255.0

    heat = np.zeros((450, 800, 3), dtype=np.float32)
    heat[:, :, 0] = 255.0
    heat[:, :, 1] = np.clip((1.0 - g) * 210.0, 0.0, 210.0)
    heat[:, :, 2] = 40.0 * (1.0 - g)
    alpha = (g * 0.62)[:, :, None]

    blended = np.asarray(base, dtype=np.float32) * (1.0 - alpha) + heat * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


class GpuVisionCritic:
    """Runs DINOv2 + CLIP on local CUDA GPU (fp16) or CPU fallback (fp32)."""

    def __init__(self, dino_id: str, clip_id: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"[GPU Critic] Loading {dino_id} & {clip_id} on {self.device} ({self.dtype})...")
        t0 = time.time()
        self.dino_proc = AutoImageProcessor.from_pretrained(dino_id)
        self.dino_model = AutoModel.from_pretrained(dino_id, torch_dtype=self.dtype).to(self.device).eval()
        self.clip_proc = AutoProcessor.from_pretrained(clip_id)
        self.clip_model = AutoModel.from_pretrained(clip_id, torch_dtype=self.dtype).to(self.device).eval()
        print(f"[GPU Critic] Models ready in {time.time() - t0:.1f}s")

    def _dino_features(self, img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        inputs = self.dino_proc(images=img.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.dino_model(**inputs).last_hidden_state[0].float()
        cls_vec = out[0]
        cls_vec = cls_vec / cls_vec.norm().clamp_min(1e-6)
        patches = out[1:]
        patches = patches / patches.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return cls_vec.cpu().numpy(), patches.cpu().numpy()

    def _clip_image_embed(self, img: Image.Image) -> np.ndarray:
        torch = self.torch
        inputs = self.clip_proc(images=img.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        with torch.inference_mode():
            feat = self.clip_model.get_image_features(**inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat[0].float()
            feat = feat / feat.norm().clamp_min(1e-6)
        return feat.cpu().numpy()

    def _clip_text_embeds(self, prompts: list[str]) -> np.ndarray:
        torch = self.torch
        inputs = self.clip_proc(text=prompts, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            feat = self.clip_model.get_text_features(**inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat.float()
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return feat.cpu().numpy()

    def score_stage(
        self,
        bp_roi: Image.Image | None,
        act_roi: Image.Image,
        fp_imgs: list[Image.Image],
        pos_prompts: list[str],
        neg_prompts: list[str],
    ) -> tuple[dict[str, Any], Image.Image | None]:
        dino_global: float | None = None
        dino_spatial_mean: float | None = None
        worst_quad: str | None = None
        worst_quad_sim: float | None = None
        quadrants: dict[str, float] | None = None
        heatmap_img: Image.Image | None = None
        clip_sim: float | None = None

        act_clip = self._clip_image_embed(act_roi)

        if bp_roi is not None:
            bp_cls, bp_patches = self._dino_features(bp_roi)
            act_cls, act_patches = self._dino_features(act_roi)
            dino_global = float(np.dot(bp_cls, act_cls))

            sim_mat = act_patches @ bp_patches.T
            best_patch_sim = sim_mat.max(axis=1)
            side = int(round(math.sqrt(len(best_patch_sim))))
            grid = best_patch_sim[: side * side].reshape((side, side))
            half = side // 2
            q_map = {
                "top_left": float(grid[:half, :half].mean()),
                "top_right": float(grid[:half, half:].mean()),
                "bottom_left": float(grid[half:, :half].mean()),
                "bottom_right": float(grid[half:, half:].mean()),
            }
            worst_quad = min(q_map, key=q_map.get)
            worst_quad_sim = round(q_map[worst_quad], 4)
            quadrants = {k: round(v, 4) for k, v in q_map.items()}
            dino_spatial_mean = round(float(grid.mean()), 4)
            heatmap_img = render_gap_heatmap(act_roi, grid)

            bp_clip = self._clip_image_embed(bp_roi)
            clip_sim = float(np.dot(bp_clip, act_clip))

        qv_margin = 0.0
        fp_margins: list[float] = []
        if pos_prompts and neg_prompts:
            pos_txt = self._clip_text_embeds(pos_prompts)
            neg_txt = self._clip_text_embeds(neg_prompts)
            qv_margin = float(np.mean(pos_txt @ act_clip) - np.mean(neg_txt @ act_clip))
            for im in fp_imgs:
                e = self._clip_image_embed(im)
                fp_margins.append(float(np.mean(pos_txt @ e) - np.mean(neg_txt @ e)))

        metrics: dict[str, Any] = {
            "has_blueprint": bp_roi is not None,
            "dino_global_sim": round(dino_global, 4) if dino_global is not None else None,
            "dino_spatial_mean": dino_spatial_mean,
            "dino_worst_quadrant": worst_quad,
            "dino_worst_quadrant_sim": worst_quad_sim,
            "dino_quadrants": quadrants,
            "clip_image_sim": round(clip_sim, 4) if clip_sim is not None else None,
            "siglip_image_sim": round(clip_sim, 4) if clip_sim is not None else None,
            "clip_qv_aesthetic_margin": round(qv_margin, 4),
            "clip_fp_margins": [round(m, 4) for m in fp_margins],
            "clip_fp_aesthetic_margin": round(float(np.mean(fp_margins)) if fp_margins else 0.0, 4),
        }
        return metrics, heatmap_img
