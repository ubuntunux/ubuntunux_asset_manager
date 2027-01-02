"""Tier 1B — Deterministic 2D tone, CIELAB palette EMD, saturation & edge density critic."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from scipy.stats import wasserstein_distance


def crop_cutaway_roi(img: Image.Image, pad_frac: float = 0.03) -> Image.Image:
    """Crops uniform background margins around floating cutaway dioramas."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    border = np.concatenate(
        [
            arr[0:6, :, :].reshape(-1, 3),
            arr[-6:, :, :].reshape(-1, 3),
            arr[:, 0:6, :].reshape(-1, 3),
            arr[:, -6:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
    mask = dist > 18.0
    if mask.mean() < 0.05:
        return img.convert("RGB")
    ys, xs = np.where(mask)
    py = int((ys.max() - ys.min()) * pad_frac)
    px = int((xs.max() - xs.min()) * pad_frac)
    y0, y1 = max(0, int(ys.min()) - py), min(h, int(ys.max()) + py + 1)
    x0, x1 = max(0, int(xs.min()) - px), min(w, int(xs.max()) + px + 1)
    return img.convert("RGB").crop((x0, y0, x1, y1))


def _rgb_to_lab(rgb_01: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0,1] -> CIE L*a*b* conversion."""
    linear = np.where(rgb_01 <= 0.04045, rgb_01 / 12.92, ((rgb_01 + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m.T
    xyz[:, :, 0] /= 0.95047
    xyz[:, :, 2] /= 1.08883
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(np.maximum(xyz, 0.0)), xyz / (3.0 * delta**2) + 4.0 / 29.0)
    l_ch = 116.0 * f[:, :, 1] - 16.0
    a_ch = 500.0 * (f[:, :, 0] - f[:, :, 1])
    b_ch = 200.0 * (f[:, :, 1] - f[:, :, 2])
    return np.stack([l_ch, a_ch, b_ch], axis=2)


def _image_stats_2d(img: Image.Image) -> dict[str, Any]:
    small = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lab = _rgb_to_lab(arr)
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    sat_accent = float(np.mean(hsv[:, :, 1] > 0.45))

    gx = sobel(lum, axis=1)
    gy = sobel(lum, axis=0)
    edge = np.hypot(gx, gy)
    grid_edges = []
    for r in range(4):
        for c in range(4):
            patch = edge[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64]
            grid_edges.append(float(patch.mean()))
    grid_arr = np.array(grid_edges, dtype=np.float32)

    p5, p50, p95 = np.percentile(lum, [5, 50, 95])
    return {
        "lum_p5": float(p5),
        "lum_p50": float(p50),
        "lum_p95": float(p95),
        "lum_range": float(p95 - p5),
        "sat_accent": sat_accent,
        "edge_mean": float(edge.mean()),
        "edge_grid_std": float(grid_arr.std()),
        "lab_l": lab[:, :, 0].ravel()[::4],
        "lab_a": lab[:, :, 1].ravel()[::4],
        "lab_b": lab[:, :, 2].ravel()[::4],
    }


def audit_visual_2d(
    bp_img: Image.Image | None,
    act_img: Image.Image,
    is_cutaway: bool = False,
) -> dict[str, Any]:
    act_roi = crop_cutaway_roi(act_img) if is_cutaway else act_img.convert("RGB")
    s_act = _image_stats_2d(act_roi)

    if bp_img is None:
        return {
            "has_blueprint": False,
            "bp_lum_p5_p50_p95": None,
            "act_lum_p5_p50_p95": [round(s_act["lum_p5"], 3), round(s_act["lum_p50"], 3), round(s_act["lum_p95"], 3)],
            "act_lum_range": round(s_act["lum_range"], 3),
            "luminance_range_ratio": None,
            "lab_emd": None,
            "lab_palette_score": None,
            "bp_sat_accent": None,
            "act_sat_accent": round(s_act["sat_accent"], 3),
            "sat_accent_ratio": None,
            "act_edge_mean": round(s_act["edge_mean"], 4),
            "act_edge_grid_std": round(s_act["edge_grid_std"], 4),
            "edge_density_ratio": None,
            "edge_variance_ratio": None,
            "bp_roi": None,
            "act_roi": act_roi,
        }

    bp_roi = crop_cutaway_roi(bp_img) if is_cutaway else bp_img.convert("RGB")
    s_bp = _image_stats_2d(bp_roi)

    lum_range_ratio = min(s_act["lum_range"] / max(s_bp["lum_range"], 1e-4), 1.25)
    emd_l = float(wasserstein_distance(s_bp["lab_l"], s_act["lab_l"])) / 100.0
    emd_a = float(wasserstein_distance(s_bp["lab_a"], s_act["lab_a"])) / 128.0
    emd_b = float(wasserstein_distance(s_bp["lab_b"], s_act["lab_b"])) / 128.0
    lab_emd = 0.40 * emd_l + 0.30 * emd_a + 0.30 * emd_b
    lab_palette_score = max(0.0, min(100.0, (1.0 - lab_emd * 2.5) * 100.0))

    sat_ratio = min(s_act["sat_accent"] / max(s_bp["sat_accent"], 1e-4), 1.5)
    edge_ratio = min(s_act["edge_mean"] / max(s_bp["edge_mean"], 1e-4), 1.5)
    edge_var_ratio = min(s_act["edge_grid_std"] / max(s_bp["edge_grid_std"], 1e-4), 1.5)

    return {
        "has_blueprint": True,
        "bp_lum_p5_p50_p95": [round(s_bp["lum_p5"], 3), round(s_bp["lum_p50"], 3), round(s_bp["lum_p95"], 3)],
        "act_lum_p5_p50_p95": [round(s_act["lum_p5"], 3), round(s_act["lum_p50"], 3), round(s_act["lum_p95"], 3)],
        "act_lum_range": round(s_act["lum_range"], 3),
        "luminance_range_ratio": round(lum_range_ratio, 3),
        "lab_emd": round(lab_emd, 4),
        "lab_palette_score": round(lab_palette_score, 1),
        "bp_sat_accent": round(s_bp["sat_accent"], 3),
        "act_sat_accent": round(s_act["sat_accent"], 3),
        "sat_accent_ratio": round(sat_ratio, 3),
        "act_edge_mean": round(s_act["edge_mean"], 4),
        "act_edge_grid_std": round(s_act["edge_grid_std"], 4),
        "edge_density_ratio": round(edge_ratio, 3),
        "edge_variance_ratio": round(edge_var_ratio, 3),
        "bp_roi": bp_roi,
        "act_roi": act_roi,
    }
