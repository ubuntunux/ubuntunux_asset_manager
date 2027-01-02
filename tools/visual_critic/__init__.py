"""Shared 3-tier visual cross-verification package for ubuntunux engines.

Generalized to `ubuntunux_asset_manager` spec v1 (`.scene`, `.hfield`,
`GLTF_SEPARATE` `.gltf`/`.bin`, and `asset_layer.json` VFS overlays):
  - Tier 1A: Deterministic 3D scene/heightfield geometry & layout hard gate
  - Tier 1B: Deterministic 2D tone, CIELAB palette EMD, saturation & edge density
  - Tier 2 : Local GPU vision critic (DINOv2 global + patch gap heatmap, CLIP)
  - Tier 3 : 2560x1600 contact sheet PNG + blind vision critic rubric prompt
"""

from __future__ import annotations

from .geometry_audit import AssetLayerResolver, HeightFieldData, audit_scene_geometry, load_gltf_bounds, load_hfield
from .visual_2d import audit_visual_2d, crop_cutaway_roi
from .contact_sheet import compute_composite_readiness, render_contact_sheet, write_blind_critic_prompt, write_summary_md

__all__ = [
    "AssetLayerResolver",
    "HeightFieldData",
    "audit_scene_geometry",
    "audit_visual_2d",
    "compute_composite_readiness",
    "crop_cutaway_roi",
    "load_gltf_bounds",
    "load_hfield",
    "render_contact_sheet",
    "write_blind_critic_prompt",
    "write_summary_md",
]
