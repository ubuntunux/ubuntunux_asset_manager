#!/usr/bin/env python3
"""Local stdio MCP server (`stoneage-audio-mcp`) keeping GPU evaluators warm across calls."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List

_REPO_ROOT = os.environ.get(
    "STONEAGE_REPO_ROOT",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Keep stdout strictly reserved for MCP JSON-RPC frames.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

try:
    from mcp.server import MCPServer as _ServerCls
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerCls

from tools.audio.proc_audio.diagnostics import save_diagnostic_png
from tools.audio.proc_audio.engines import ENGINE_REGISTRY, migrate_recipe, render_recipe_with_stems
from tools.audio.proc_audio.evolution import batch_mutate, crossover_presets, evolve_recipe, pin_candidate
from tools.audio.proc_audio.gpu_eval import get_gpu_evaluator
from tools.audio.proc_audio.io_ogg import read_audio, write_audio
from tools.audio.proc_audio.mastering import (
    PEDALBOARD_PRESETS,
    apply_post_fx,
    make_seamless_loop,
    master_audio,
)
from tools.audio.proc_audio.promote import CATEGORY_TARGETS, promote_audio
from tools.audio.proc_audio.sc_backend import lint_sc_source
from tools.audio.proc_audio.textures import apply_texture_chain, list_micro_ir_presets
from tools.audio.sc_pipeline import critique_audio

DEFAULT_PRESETS_DIR = os.path.join(
    _REPO_ROOT, "resources", "externals", "source_assets", "procedural_audio", "presets"
)

mcp = _ServerCls("stoneage-audio")


def _load_recipe(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return migrate_recipe(json.load(fh))


def _resolve_presets_dir(recipe_path: str) -> str:
    parent = os.path.dirname(os.path.dirname(os.path.abspath(recipe_path)))
    cand = os.path.join(parent, "presets")
    return cand if os.path.isdir(cand) else DEFAULT_PRESETS_DIR


def _dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


@mcp.tool()
def audio_doctor() -> str:
    """Check health of SuperCollider, Python audio engines, CUDA GPU, CLAP, and pedalboard."""
    with contextlib.redirect_stdout(sys.stderr):
        return _dumps(
            {
                "sclang": shutil.which("sclang"),
                "scsynth": shutil.which("scsynth"),
                "engines": sorted(ENGINE_REGISTRY.keys()),
                "micro_ir_presets": list_micro_ir_presets(),
                "pedalboard_presets": sorted(PEDALBOARD_PRESETS.keys()),
                "gpu_eval": get_gpu_evaluator().status(),
            }
        )


@mcp.tool()
def audio_render_nrt(
    recipe_or_scd: str,
    out_wav: str,
    macros: Dict[str, float] | None = None,
    overrides: Dict[str, Any] | None = None,
    solo: List[str] | None = None,
    mute: List[str] | None = None,
    stems_dir: str | None = None,
    diag_png: str | None = None,
    category: str = "sfx",
    seed: int | None = None,
    duration_sec: float = 1.2,
    synthdef: str | None = None,
) -> str:
    """Lint and render a v2 .data recipe or .scd SynthDef to float32 WAV with optional stems & PNG."""
    with contextlib.redirect_stdout(sys.stderr):
        if recipe_or_scd.lower().endswith(".scd"):
            with open(recipe_or_scd, "r", encoding="utf-8") as fh:
                lint_res = lint_sc_source(fh.read(), category=category)
            if not lint_res["ok"]:
                return _dumps({"ok": False, "stage": "lint", "lint": lint_res})
            recipe: Dict[str, Any] = {
                "schema_version": 2,
                "name": os.path.splitext(os.path.basename(recipe_or_scd))[0],
                "sample_rate": 44100,
                "channels": 2 if category == "ambient" else 1,
                "duration_sec": float(duration_sec),
                "target_lufs": float(CATEGORY_TARGETS.get(category, CATEGORY_TARGETS["sfx"])["target_lufs"]),
                "layers": [
                    {
                        "name": "sc_main",
                        "engine": "sc_nrt",
                        "params": {"scd_path": recipe_or_scd, "synthdef": synthdef, "lint_category": category},
                    }
                ],
            }
            presets_dir = DEFAULT_PRESETS_DIR
        else:
            recipe = _load_recipe(recipe_or_scd)
            presets_dir = _resolve_presets_dir(recipe_or_scd)

        audio, sr, meta, stems = render_recipe_with_stems(
            recipe,
            presets_dir,
            overrides=overrides,
            macros=macros,
            solo=set(solo) if solo else None,
            mute=set(mute) if mute else None,
            seed_override=seed,
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        write_audio(out_wav, audio, sr)
        stem_paths: Dict[str, str] = {}
        if stems_dir:
            os.makedirs(stems_dir, exist_ok=True)
            for name, buf in stems.items():
                sp = os.path.join(stems_dir, f"stem_{name}.wav")
                write_audio(sp, buf, sr)
                stem_paths[name] = os.path.abspath(sp)

        rep = critique_audio(out_wav, category=category, is_loop=meta["loop"])
        png_out = save_diagnostic_png(out_wav, diag_png, report=rep.to_dict(), title=meta["name"]) if diag_png else None
        return _dumps(
            {
                "ok": rep.ok,
                "out_wav": os.path.abspath(out_wav),
                "stems": stem_paths,
                "diag_png": png_out,
                "critique": rep.to_dict(),
            }
        )


@mcp.tool()
def audio_analyze(
    audio_path: str,
    category: str = "sfx",
    is_loop: bool = False,
    ref_path: str | None = None,
    positive_prompts: List[str] | None = None,
    negative_prompts: List[str] | None = None,
    use_gpu: bool = True,
    diag_png: str | None = None,
    allow_tonal: bool | None = None,
) -> str:
    """Analyze an audio file with Acoustic Critic, optional GPU auraloss/CLAP, and diagnostic PNG."""
    with contextlib.redirect_stdout(sys.stderr):
        rep = critique_audio(
            audio_path,
            category=category,
            is_loop=is_loop,
            ref_path=ref_path,
            allow_tonal=allow_tonal,
        )
        payload = rep.to_dict()
        if use_gpu and (positive_prompts or ref_path):
            import numpy as np

            data, sr = read_audio(audio_path)
            ref_m = None
            if ref_path:
                rdata, _ = read_audio(ref_path)
                ref_m = np.mean(rdata.astype(np.float32), axis=1) if rdata.ndim == 2 else rdata.astype(np.float32)
            g = get_gpu_evaluator().evaluate_candidates(
                [data],
                sr=sr,
                category=category,
                ref_audio=ref_m,
                positive_prompts=positive_prompts,
                negative_prompts=negative_prompts,
                use_gpu=True,
            )[0]
            payload["gpu_eval"] = g
            payload["clap_contrastive"] = g.get("clap_contrastive")
            payload["score"] = g.get("score")
        if diag_png:
            payload["diag_png"] = save_diagnostic_png(audio_path, diag_png, report=payload, ref_path=ref_path)
        return _dumps(payload)


@mcp.tool()
def audio_batch_mutate(
    recipe_path: str,
    out_dir: str,
    count: int = 12,
    spread: float = 0.25,
    ref_path: str | None = None,
    positive_prompts: List[str] | None = None,
    negative_prompts: List[str] | None = None,
    category: str = "sfx",
    seed: int = 42,
    use_gpu: bool = True,
) -> str:
    """Generate Sobol-mutated variations, score on GPU, and emit comparison_grid.png + manifest.json."""
    with contextlib.redirect_stdout(sys.stderr):
        recipe = _load_recipe(recipe_path)
        manifest = batch_mutate(
            recipe,
            presets_dir=_resolve_presets_dir(recipe_path),
            out_dir=out_dir,
            count=count,
            spread=spread,
            ref_path=ref_path,
            positive_prompts=positive_prompts,
            negative_prompts=negative_prompts,
            category=category,
            seed=seed,
            use_gpu=use_gpu,
        )
        return _dumps({k: v for k, v in manifest.items() if k != "base_recipe"})


@mcp.tool()
def audio_crossover_or_pin(
    action: str,
    manifest_path: str,
    id_a: int,
    id_b: int | None = None,
    out_path_or_dir: str | None = None,
    alpha: float = 0.5,
    count: int = 6,
    ref_path: str | None = None,
    positive_prompts: List[str] | None = None,
    category: str = "sfx",
    use_gpu: bool = True,
) -> str:
    """Either `crossover` two candidates from a manifest or `pin` one winner to a v2 .data recipe."""
    with contextlib.redirect_stdout(sys.stderr):
        act = action.strip().lower()
        if act == "pin":
            if not out_path_or_dir:
                return _dumps({"ok": False, "error": "out_path_or_dir required for action='pin'"})
            return _dumps(pin_candidate(manifest_path, candidate_id=id_a, out_recipe_path=out_path_or_dir))
        if act == "crossover":
            if id_b is None or not out_path_or_dir:
                return _dumps({"ok": False, "error": "id_b and out_path_or_dir required for action='crossover'"})
            manifest = crossover_presets(
                manifest_path,
                id_a=id_a,
                id_b=id_b,
                presets_dir=DEFAULT_PRESETS_DIR,
                out_dir=out_path_or_dir,
                alpha=alpha,
                count=count,
                ref_path=ref_path,
                positive_prompts=positive_prompts,
                category=category,
                use_gpu=use_gpu,
            )
            return _dumps({k: v for k, v in manifest.items() if k != "base_recipe"})
        return _dumps({"ok": False, "error": f"Unknown action '{action}' (expected 'crossover' or 'pin')"})


@mcp.tool()
def audio_evolve(
    recipe_path: str,
    out_dir: str,
    trials: int = 24,
    ref_path: str | None = None,
    positive_prompts: List[str] | None = None,
    negative_prompts: List[str] | None = None,
    category: str = "sfx",
    seed: int = 42,
    use_gpu: bool = True,
) -> str:
    """Run Optuna CMA-ES optimization guided by Hard Gate + GPU auraloss + Contrastive CLAP."""
    with contextlib.redirect_stdout(sys.stderr):
        recipe = _load_recipe(recipe_path)
        manifest = evolve_recipe(
            recipe,
            presets_dir=_resolve_presets_dir(recipe_path),
            out_dir=out_dir,
            trials=trials,
            ref_path=ref_path,
            positive_prompts=positive_prompts,
            negative_prompts=negative_prompts,
            category=category,
            seed=seed,
            use_gpu=use_gpu,
        )
        return _dumps({k: v for k, v in manifest.items() if k != "base_recipe"})


@mcp.tool()
def audio_master_and_promote(
    in_wav: str,
    rel_sound_path: str,
    category: str = "sfx",
    is_loop: bool = False,
    xfade_sec: float = 0.0,
    texture_preset: str | None = None,
    pedalboard_preset: str | None = None,
    bank_rel_path: str | None = None,
    update_manifest: bool = True,
    allow_tonal: bool | None = None,
    dry_run: bool = False,
) -> str:
    """Master (Micro-IR + pedalboard + loop + LUFS) and safely promote .ogg into resources/."""
    _ = allow_tonal
    with contextlib.redirect_stdout(sys.stderr):
        import tempfile

        audio, sr = read_audio(in_wav)
        if texture_preset:
            audio = apply_texture_chain(audio, sr, {"micro_ir": texture_preset, "wet_mix": 0.30})
        if pedalboard_preset:
            audio = apply_post_fx(audio, sr, post_cfg={"pedalboard": pedalboard_preset}, is_loop=is_loop)
        if is_loop and xfade_sec > 0.0:
            loop_sec = max(0.1, (audio.shape[0] / sr) - xfade_sec)
            audio = make_seamless_loop(audio, sr, warmup_sec=0.0, loop_sec=loop_sec, xfade_sec=xfade_sec)
        target_lufs = float(CATEGORY_TARGETS.get(category, CATEGORY_TARGETS["sfx"])["target_lufs"])
        audio = master_audio(audio, sr, target_lufs=target_lufs, peak_limit_db=-1.5)

        with tempfile.TemporaryDirectory(prefix="mcp_promote_") as td:
            staged = os.path.join(td, "mastered.wav")
            write_audio(staged, audio, sr)
            res = promote_audio(
                staged,
                rel_sound_path=rel_sound_path,
                category=category,
                is_loop=is_loop,
                target_lufs=target_lufs,
                bank_rel_path=bank_rel_path,
                update_manifest=update_manifest,
                dry_run=dry_run,
            )
        return _dumps(res)


if __name__ == "__main__":
    mcp.run(transport="stdio")
