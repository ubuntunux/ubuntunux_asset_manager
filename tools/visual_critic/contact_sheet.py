"""Tier 3 — Standardized 2560x1600 contact sheet, readiness scoring, summary & blind rubric prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLIND_RUBRIC = [
    {
        "key": "macro_silhouette_and_framing",
        "title": "Macro silhouette & framing",
        "criteria": "Clear arena/diorama silhouette, proper horizon or set framing, no unintended voids or clipping seams.",
    },
    {
        "key": "landmark_and_sightline_readability",
        "title": "Landmark & sightline readability",
        "criteria": "From both quarter-view and FP1..FP4 shots, can the player immediately read actors, objectives, and spatial depth?",
    },
    {
        "key": "terrain_relief_and_grounding",
        "title": "Terrain relief & grounding",
        "criteria": "Layered elevation/environment craft, zero floating actors or props, zero placeholder flat slabs or missing assets.",
    },
    {
        "key": "composition_and_negative_space",
        "title": "Composition & negative space",
        "criteria": "Balanced focal hierarchy with clean playable space and intentional environmental framing.",
    },
    {
        "key": "lighting_contrast_and_atmosphere",
        "title": "Lighting contrast & atmosphere",
        "criteria": "Strong shadow/highlight separation, coherent color temperature, material specular response, and atmospheric depth.",
    },
    {
        "key": "first_person_playability_feel",
        "title": "Eye-level gameplay feel",
        "criteria": "Inspect FP1..FP4 closely. Flag obstructed views, awkward camera angles, empty backdrops, or poor figure-ground contrast.",
    },
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _fit_tile(img: Image.Image, size: tuple[int, int], bg: tuple[int, int, int] = (20, 24, 30)) -> Image.Image:
    tw, th = size
    canvas = Image.new("RGB", (tw, th), bg)
    src = img.convert("RGB")
    sw, sh = src.size
    scale = min(tw / max(sw, 1), th / max(sh, 1))
    nw, nh = max(1, int(sw * scale)), max(1, int(sh * scale))
    resized = src.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _placeholder_tile(size: tuple[int, int], title: str, subtitle: str) -> Image.Image:
    tw, th = size
    canvas = Image.new("RGB", (tw, th), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([14, 14, tw - 14, th - 14], outline=(68, 78, 98), width=2)
    f_t = _load_font(22)
    f_s = _load_font(16)
    draw.text((tw // 2, th // 2 - 18), title, fill=(175, 192, 215), font=f_t, anchor="mm")
    draw.text((tw // 2, th // 2 + 20), subtitle, fill=(120, 136, 158), font=f_s, anchor="mm")
    return canvas


def compute_composite_readiness(
    t1a: dict[str, Any],
    t1b: dict[str, Any],
    t2: dict[str, Any] | None,
    thresholds: dict[str, Any] | None = None,
) -> float:
    _ = thresholds
    geom_score = max(0.0, 100.0 - len(t1a["defects"]) * 18.0)

    if t1b.get("has_blueprint"):
        vis2d_score = (
            0.35 * (float(t1b["luminance_range_ratio"]) * 100.0)
            + 0.35 * float(t1b["lab_palette_score"])
            + 0.15 * min(float(t1b["sat_accent_ratio"]), 1.0) * 100.0
            + 0.15 * min(float(t1b["edge_density_ratio"]), 1.0) * 100.0
        )
    else:
        lum_range = float(t1b.get("act_lum_range", 0.0))
        sat = float(t1b.get("act_sat_accent", 0.0))
        edge = float(t1b.get("act_edge_mean", 0.0))
        vis2d_score = (
            0.45 * min(lum_range / 0.65, 1.0) * 100.0
            + 0.25 * min(sat / 0.35, 1.0) * 100.0
            + 0.30 * min(edge / 0.18, 1.0) * 100.0
        )
    vis2d_score = max(0.0, min(100.0, vis2d_score))

    if t2 is None:
        return round(0.55 * geom_score + 0.45 * vis2d_score, 1)

    if t2.get("dino_global_sim") is not None and t2.get("clip_image_sim") is not None:
        gpu_score = (
            0.40 * max(0.0, min(1.0, (float(t2["dino_global_sim"]) - 0.15) / 0.70)) * 100.0
            + 0.35 * max(0.0, min(1.0, (float(t2["clip_image_sim"]) - 0.30) / 0.55)) * 100.0
            + 0.25 * max(0.0, min(1.0, (float(t2["clip_fp_aesthetic_margin"]) + 0.08) / 0.16)) * 100.0
        )
    else:
        qv_m = float(t2.get("clip_qv_aesthetic_margin", 0.0))
        fp_m = float(t2.get("clip_fp_aesthetic_margin", 0.0))
        gpu_score = (
            0.40 * max(0.0, min(1.0, (qv_m + 0.08) / 0.16)) * 100.0
            + 0.60 * max(0.0, min(1.0, (fp_m + 0.08) / 0.16)) * 100.0
        )
    return round(0.35 * geom_score + 0.25 * vis2d_score + 0.40 * gpu_score, 1)


def render_contact_sheet(
    project_name: str,
    stage_cfg: dict[str, Any],
    bp_img: Image.Image | None,
    act_img: Image.Image,
    heatmap_img: Image.Image | None,
    fp_imgs: list[tuple[str, Image.Image]],
    t1a: dict[str, Any],
    t1b: dict[str, Any],
    t2: dict[str, Any] | None,
    readiness: float,
    baseline_entry: dict[str, Any] | None,
    out_path: Path,
    thresholds: dict[str, Any] | None = None,
) -> None:
    th_cfg = thresholds or {}
    min_dino = float(th_cfg.get("min_dino_sim", 0.62))
    min_clip = float(th_cfg.get("min_clip_sim", 0.72))
    min_fp = float(th_cfg.get("min_fp_aesthetic_margin", 0.02))

    w, h = 2560, 1600
    canvas = Image.new("RGB", (w, h), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(30)
    f_head = _load_font(20)
    f_body = _load_font(18)

    t2_ok = True
    if t2 is not None:
        if t2.get("dino_global_sim") is not None:
            t2_ok = float(t2["dino_global_sim"]) >= min_dino
        else:
            t2_ok = float(t2.get("clip_fp_aesthetic_margin", 0.0)) >= min_fp
    status = "PASS" if (t1a["pass"] and t2_ok) else "FAIL"
    badge_col = (42, 160, 92) if status == "PASS" else (210, 72, 62)

    draw.rectangle([0, 0, w, 68], fill=(24, 29, 38))
    draw.text((28, 16), f"{project_name} Visual Cross-Verification  |  {stage_cfg['label']}", fill=(240, 244, 250), font=f_title)
    draw.rounded_rectangle([w - 420, 12, w - 28, 56], radius=8, fill=badge_col)
    draw.text((w - 398, 20), f"READINESS: {readiness:5.1f} / 100  [{status}]", fill=(255, 255, 255), font=f_head)

    # Top row: 3 wide tiles
    top_y = 92
    tw, th = 824, 490
    gap = 18
    x0 = 26
    sid = stage_cfg["id"]
    bp_tile = (
        _fit_tile(bp_img, (tw - 4, th - 4))
        if bp_img is not None
        else _placeholder_tile(
            (tw - 4, th - 4),
            "NO BLUEPRINT CONFIGURED",
            f"Drop image at docs/visual_blueprints/blueprint_{sid}.jpg",
        )
    )
    heat_tile = (
        _fit_tile(heatmap_img, (tw - 4, th - 4))
        if heatmap_img is not None
        else _placeholder_tile(
            (tw - 4, th - 4),
            "GAP HEATMAP REQUIRES BLUEPRINT",
            "CLIP zero-shot prompt scoring active" if t2 is not None else "GPU critic disabled (--no-gpu)",
        )
    )
    top_tiles = [
        ("TARGET BLUEPRINT", bp_tile),
        ("ACTUAL ENGINE (QUARTER-VIEW)", _fit_tile(act_img, (tw - 4, th - 4))),
        ("DINOv2 SPATIAL GAP HEATMAP (RED = LOW MATCH)", heat_tile),
    ]
    for i, (caption, tile) in enumerate(top_tiles):
        tx = x0 + i * (tw + gap)
        draw.rectangle([tx, top_y, tx + tw, top_y + th + 32], fill=(28, 33, 44), outline=(58, 66, 84), width=2)
        draw.text((tx + 12, top_y + 6), caption, fill=(210, 222, 240), font=f_head)
        canvas.paste(tile, (tx + 2, top_y + 30))

    # Middle row: 4 player-eye-level shots
    mid_y = top_y + th + 54
    fw, fh = 613, 390
    fgap = 18
    for i in range(4):
        tx = x0 + i * (fw + fgap)
        label, im = fp_imgs[i] if i < len(fp_imgs) else (f"FP{i + 1} (missing)", Image.new("RGB", (320, 180), (40, 20, 20)))
        draw.rectangle([tx, mid_y, tx + fw, mid_y + fh + 32], fill=(28, 33, 44), outline=(58, 66, 84), width=2)
        draw.text((tx + 12, mid_y + 6), f"EYE-LEVEL {label.upper()}", fill=(205, 220, 235), font=f_head)
        canvas.paste(_fit_tile(im, (fw - 4, fh - 4)), (tx + 2, mid_y + 30))

    # Bottom metrics panel
    bot_y = mid_y + fh + 52
    draw.rectangle([26, bot_y, w - 26, h - 24], fill=(23, 27, 36), outline=(60, 68, 86), width=2)

    col_x = [48, 920, 1740]
    # Col 1: Tier 1A Geometry
    draw.text((col_x[0], bot_y + 18), "TIER 1A — 3D GEOMETRY HARD GATE", fill=(255, 205, 110), font=f_head)
    defect_text = ", ".join(t1a["defects"]) if t1a["defects"] else "None"
    d1 = f"Defects: {defect_text[:66]}"
    d2 = f"         {defect_text[66:138]}" if len(defect_text) > 66 else ""
    hf_str = (
        f"{t1a['hfield_grid_dims'][0]}x{t1a['hfield_grid_dims'][1]} ({t1a['hfield_cell_size_m']:.2f}m)"
        if t1a.get("has_hfield") and t1a.get("hfield_grid_dims")
        else "MISSING"
    )
    t1a_lines = [
        f"Gate: {'PASS' if t1a['pass'] else 'FAIL'}  |  Dummy: {t1a['dummy_placeholder']}  |  Lights: {t1a['light_count']}",
        f"Actors: {t1a['actor_count']}  |  Props: {t1a['prop_count']}  |  Missing Refs: {len(t1a['missing_asset_refs'])}",
        f"HField: {hf_str}  |  Holes: {t1a['hfield_hole_count']}",
        f"Relief (P95-P5): {t1a['terrain_relief_m']:.2f}m  |  Y Range: {t1a.get('hfield_y_range')}",
        f"Floating: {len(t1a['floating_objects'])}  |  Kitbash: {t1a['kitbash_modules']} ({t1a['unique_kitbash_types']} types)",
        f"Forbidden Hits: {len(t1a['forbidden_asset_hits'])}  |  Foliage R: {t1a['foliage_clark_evans_r']}",
        d1,
    ]
    if d2:
        t1a_lines.append(d2)
    for li, line in enumerate(t1a_lines):
        col = (255, 120, 110) if (line.startswith("Defects:") or line.startswith("         ")) and t1a["defects"] else (225, 232, 240)
        draw.text((col_x[0], bot_y + 56 + li * 34), line, fill=col, font=f_body)

    # Col 2: Tier 1B 2D Tone/Palette/Density
    draw.text((col_x[1], bot_y + 18), "TIER 1B — 2D TONE / PALETTE / DENSITY", fill=(120, 220, 255), font=f_head)
    if t1b.get("has_blueprint"):
        t1b_lines = [
            f"Blueprint Lum (P5/P50/P95): {t1b['bp_lum_p5_p50_p95']}",
            f"Actual    Lum (P5/P50/P95): {t1b['act_lum_p5_p50_p95']}",
            f"Luminance Range Ratio: {t1b['luminance_range_ratio']:.3f}  (target >= 0.65)",
            f"CIELAB Palette Score:  {t1b['lab_palette_score']:.1f}/100  (EMD={t1b['lab_emd']:.4f})",
            f"Sat Accent (>0.45): BP={t1b['bp_sat_accent']:.3f}  ACT={t1b['act_sat_accent']:.3f}  ({t1b['sat_accent_ratio']:.2f}x)",
            f"4x4 Edge Density Ratio: {t1b['edge_density_ratio']:.2f}x  |  Var Ratio: {t1b['edge_variance_ratio']:.2f}x",
        ]
    else:
        t1b_lines = [
            "Mode: Standalone (no blueprint configured)",
            f"Actual Lum (P5/P50/P95): {t1b['act_lum_p5_p50_p95']}",
            f"Actual Lum Range (P95-P5): {t1b['act_lum_range']:.3f}",
            f"Saturation Accent (>0.45): {t1b['act_sat_accent']:.3f}",
            f"4x4 Edge Mean: {t1b['act_edge_mean']:.4f}",
            f"4x4 Edge Spatial Std: {t1b['act_edge_grid_std']:.4f}",
        ]
    for li, line in enumerate(t1b_lines):
        draw.text((col_x[1], bot_y + 56 + li * 34), line, fill=(225, 232, 240), font=f_body)

    # Col 3: Tier 2 GPU Vision Critic
    draw.text((col_x[2], bot_y + 18), "TIER 2 — GPU VISION CRITIC (DINOv2 + CLIP)", fill=(160, 240, 170), font=f_head)
    if t2 is not None:
        base_t2 = (baseline_entry or {}).get("tier2") or {}
        if t2.get("dino_global_sim") is not None:
            delta_str = ""
            if base_t2.get("dino_global_sim") is not None and base_t2.get("clip_image_sim") is not None:
                bd = float(base_t2["dino_global_sim"])
                bc = float(base_t2["clip_image_sim"])
                delta_str = f"Delta vs Base: DINO {t2['dino_global_sim'] - bd:+.3f} | CLIP {t2['clip_image_sim'] - bc:+.3f}"
            t2_lines = [
                f"DINOv2 Global Sim:   {t2['dino_global_sim']:.4f}  (target >= {min_dino:.2f})",
                f"DINOv2 Spatial Mean: {t2['dino_spatial_mean']:.4f}",
                f"Weakest Quadrant:    {t2['dino_worst_quadrant']} ({t2['dino_worst_quadrant_sim']:.3f})",
                f"CLIP Global Sim:     {t2['clip_image_sim']:.4f}  (target >= {min_clip:.2f})",
                f"FP Aesthetic Margin: {t2['clip_fp_aesthetic_margin']:+.4f}  (target >= {min_fp:+.2f})",
                f"FP1..FP4 Margins:    {t2['clip_fp_margins']}",
                delta_str or "Baseline Run (no prior delta)",
            ]
        else:
            delta_str = ""
            if base_t2.get("clip_fp_aesthetic_margin") is not None:
                bf = float(base_t2["clip_fp_aesthetic_margin"])
                delta_str = f"Delta vs Base: FP Margin {t2['clip_fp_aesthetic_margin'] - bf:+.4f}"
            t2_lines = [
                "Mode: CLIP Zero-Shot (no blueprint)",
                f"QV Aesthetic Margin: {t2['clip_qv_aesthetic_margin']:+.4f}  (target >= {min_fp:+.2f})",
                f"FP Aesthetic Margin: {t2['clip_fp_aesthetic_margin']:+.4f}  (target >= {min_fp:+.2f})",
                f"FP1..FP4 Margins:    {t2['clip_fp_margins']}",
                delta_str or "Baseline Run (no prior delta)",
            ]
    else:
        t2_lines = ["GPU Critic skipped (--no-gpu)"]
    for li, line in enumerate(t2_lines):
        draw.text((col_x[2], bot_y + 56 + li * 34), line, fill=(225, 232, 240), font=f_body)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def write_blind_critic_prompt(
    out_dir: Path,
    project_name: str,
    stage_ids: list[str],
    rubric: list[dict[str, str]] | None = None,
    min_avg: float = 8.0,
    min_floor: float = 7.0,
) -> None:
    items = rubric if rubric else DEFAULT_BLIND_RUBRIC
    lines = [
        f"# {project_name} Blind Vision Critic Rubric (Tier 3 — Independent Subagent)",
        "",
        "Inspect ONLY the attached `contact_sheet_<stage>.png` image(s). Do NOT assume prior progress or author intent.",
        "Score each stage strictly from **0 to 10** across all dimensions and list concrete visible defects:",
        "",
    ]
    for idx, item in enumerate(items, start=1):
        lines.append(f"{idx}. **{item['key']}** ({item.get('title', item['key'])}): {item['criteria']}")

    lines.extend(
        [
            "",
            f"**Pass Gate**: average >= **{min_avg:.1f} / 10**, lowest single dimension >= **{min_floor:.1f} / 10**.",
            "",
            "## Expected JSON Output Format",
            "```json",
            "{",
        ]
    )
    score_stub = ", ".join(f'"{it["key"]}": 0' for it in items)
    for i, sid in enumerate(stage_ids):
        comma = "," if i < len(stage_ids) - 1 else ""
        lines.append(f'  "{sid}": {{ "scores": {{{score_stub}}}, "avg": 0.0, "pass": false, "top_defects": [] }}{comma}')
    lines.extend(["}", "```"])
    (out_dir / "blind_critic_prompt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_md(
    out_dir: Path,
    project_name: str,
    results: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> None:
    lines = [
        f"# {project_name} Visual Cross-Verification Summary",
        "",
        "| Stage | Readiness | T1A Geom | Defects | Lum Ratio / Range | LAB Pal | DINOv2 | CLIP Sim | QV Margin | FP Margin | Weak Quad |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sid, r in results.items():
        t1a = r["tier1a"]
        t1b = r.get("tier1b") or {}
        t2 = r.get("tier2") or {}
        defects_short = ", ".join(t1a["defects"][:3]) + ("..." if len(t1a["defects"]) > 3 else "")
        lum_cell = (
            f"{t1b['luminance_range_ratio']}"
            if t1b.get("luminance_range_ratio") is not None
            else f"rng:{t1b.get('act_lum_range', '-')}"
        )
        dino_val = t2.get("dino_global_sim")
        d_delta = ""
        base_t2 = ((baseline or {}).get("stages", {}).get(sid) or {}).get("tier2") or {}
        if dino_val is not None and base_t2.get("dino_global_sim") is not None:
            d_delta = f" ({dino_val - base_t2['dino_global_sim']:+.3f})"
        clip_sim = t2.get("clip_image_sim")
        qv_m = t2.get("clip_qv_aesthetic_margin")
        fp_m = t2.get("clip_fp_aesthetic_margin")
        lines.append(
            f"| `{sid}` | **{r['readiness']:.1f}** | {'PASS' if t1a['pass'] else 'FAIL'} | "
            f"{defects_short or 'None'} | "
            f"{lum_cell} | "
            f"{t1b.get('lab_palette_score') if t1b.get('lab_palette_score') is not None else '-'} | "
            f"{f'{dino_val}{d_delta}' if dino_val is not None else '-'} | "
            f"{clip_sim if clip_sim is not None else '-'} | "
            f"{f'{qv_m:+.4f}' if qv_m is not None else '-'} | "
            f"{f'{fp_m:+.4f}' if fp_m is not None else '-'} | "
            f"{t2.get('dino_worst_quadrant') or '-'} |"
        )
    (out_dir / "audit_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
