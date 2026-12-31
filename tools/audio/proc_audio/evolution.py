"""Sobol batch mutation, human-in-the-loop crossover, pin, and Optuna CMA-ES evolution."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from .diagnostics import save_comparison_grid_png
from .engines import apply_dot_overrides, migrate_recipe, render_recipe
from .gpu_eval import get_gpu_evaluator
from .io_ogg import read_audio, write_audio

_SKIP_PARAM_KEYS = frozenset({"seed", "seed_offset", "out", "dur", "duration_sec", "sample_rate", "channels"})


def _get_dotted(data: Dict[str, Any], path: str) -> Any:
    cur: Any = data
    for p in path.split("."):
        cur = cur[int(p)] if isinstance(cur, list) else cur[p]
    return cur


def build_search_space(
    recipe: Dict[str, Any],
    bounds_spec: Dict[str, Sequence[float]] | None = None,
    spread: float = 0.25,
) -> List[Tuple[str, float, float]]:
    """Build `(dotted_path, lo, hi)` search bounds from recipe `tune_bounds` or auto-discovery."""
    raw_bounds = bounds_spec if bounds_spec else recipe.get("tune_bounds")
    space: List[Tuple[str, float, float]] = []
    if isinstance(raw_bounds, dict) and raw_bounds:
        for path, pair in raw_bounds.items():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            lo, hi = float(pair[0]), float(pair[1])
            if hi <= lo:
                continue
            space.append((str(path), lo, hi))
        if space:
            return space

    # Auto-discover scalar numeric params inside enabled layers + post.
    eff_spread = max(0.05, min(0.8, float(spread)))
    for idx, layer in enumerate(recipe.get("layers", [])):
        if not layer.get("enabled", True):
            continue
        params = layer.get("params", {}) or {}
        if isinstance(params.get("args"), dict):
            for k, v in params["args"].items():
                if k in _SKIP_PARAM_KEYS or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                fv = float(v)
                if abs(fv) < 1e-6:
                    continue
                delta = max(abs(fv) * eff_spread, 0.05)
                lo, hi = fv - delta, fv + delta
                if fv > 0.0:
                    lo = max(fv * 0.25, lo)
                space.append((f"layers.{idx}.params.args.{k}", lo, hi))
        else:
            for k, v in params.items():
                if k in _SKIP_PARAM_KEYS or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                fv = float(v)
                if abs(fv) < 1e-6:
                    continue
                delta = max(abs(fv) * eff_spread, 0.05)
                lo, hi = fv - delta, fv + delta
                if fv > 0.0:
                    lo = max(fv * 0.25, lo)
                space.append((f"layers.{idx}.params.{k}", lo, hi))
    return space


def _extract_current_vec(recipe: Dict[str, Any], space: Sequence[Tuple[str, float, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for path, lo, hi in space:
        try:
            val = float(_get_dotted(recipe, path))
        except Exception:
            val = 0.5 * (lo + hi)
        out[path] = round(float(np.clip(val, lo, hi)), 5)
    return out


def _load_ref_mono(ref_path: str | None) -> tuple[np.ndarray | None, int | None]:
    if not ref_path:
        return None, None
    data, sr = read_audio(ref_path)
    mono = np.mean(data.astype(np.float32), axis=1) if data.ndim == 2 else data.astype(np.float32)
    return mono, int(sr)


def batch_mutate(
    recipe: Dict[str, Any],
    presets_dir: str,
    out_dir: str,
    count: int = 12,
    spread: float = 0.25,
    ref_path: str | None = None,
    positive_prompts: Sequence[str] | None = None,
    negative_prompts: Sequence[str] | None = None,
    category: str = "sfx",
    seed: int = 42,
    use_gpu: bool = True,
    sample_rate_override: int | None = None,
    custom_overrides_list: Sequence[Dict[str, float]] | None = None,
) -> Dict[str, Any]:
    """Generate, render, evaluate, and rank Sobol-mutated candidates + comparison PNG."""
    t0 = time.perf_counter()
    cfg = migrate_recipe(recipe)
    os.makedirs(out_dir, exist_ok=True)
    space = build_search_space(cfg, spread=spread)
    if custom_overrides_list is not None:
        param_sets = [dict(p) for p in custom_overrides_list]
    else:
        n_total = max(2, int(count))
        baseline = _extract_current_vec(cfg, space)
        param_sets = [baseline]
        if space:
            sampler = qmc.Sobol(d=len(space), scramble=True, seed=int(seed))
            n_need = n_total - 1
            m_pow = max(0, int(math.ceil(math.log2(max(1, n_need)))))
            raw = sampler.random_base2(m_pow)[:n_need]
            for row in raw:
                p: Dict[str, float] = {}
                for j, (path, lo, hi) in enumerate(space):
                    p[path] = round(float(lo + row[j] * (hi - lo)), 5)
                param_sets.append(p)
        else:
            for _ in range(n_total - 1):
                param_sets.append(dict(baseline))

    rendered_audios: List[np.ndarray] = []
    rendered_srs: List[int] = []
    wav_paths: List[str] = []
    for idx, overrides in enumerate(param_sets):
        cand_seed = int(cfg.get("seed", 1337)) + idx * 17
        audio, sr, _ = render_recipe(
            cfg,
            presets_dir,
            overrides=overrides,
            seed_override=cand_seed,
            sample_rate_override=sample_rate_override,
        )
        wav_p = os.path.join(out_dir, f"cand_{idx:02d}.wav")
        write_audio(wav_p, audio, sr)
        rendered_audios.append(audio)
        rendered_srs.append(sr)
        wav_paths.append(wav_p)

    t_render = time.perf_counter() - t0
    eff_sr = rendered_srs[0] if rendered_srs else 44100

    ref_audio, ref_sr = _load_ref_mono(ref_path)
    if ref_audio is not None and ref_sr is not None and ref_sr != eff_sr:
        from scipy import signal as sp_sig

        g = math.gcd(ref_sr, eff_sr)
        ref_audio = sp_sig.resample_poly(ref_audio, eff_sr // g, ref_sr // g).astype(np.float32)

    t_eval0 = time.perf_counter()
    evaluator = get_gpu_evaluator()
    metrics_list = evaluator.evaluate_candidates(
        rendered_audios,
        sr=eff_sr,
        category=category,
        audit_profile=cfg.get("audit_profile"),
        ref_audio=ref_audio,
        positive_prompts=positive_prompts,
        negative_prompts=negative_prompts,
        use_gpu=use_gpu,
    )
    t_eval = time.perf_counter() - t_eval0

    candidates: List[Dict[str, Any]] = []
    for idx, (overrides, wav_p, metrics) in enumerate(zip(param_sets, wav_paths, metrics_list)):
        entry = {
            "id": idx,
            "is_baseline": idx == 0 and custom_overrides_list is None,
            "wav_path": os.path.abspath(wav_p),
            "sr": eff_sr,
            "params": overrides,
            **metrics,
        }
        candidates.append(entry)

    ranked = sorted(candidates, key=lambda c: float(c["score"]), reverse=True)
    grid_png = os.path.join(out_dir, "comparison_grid.png")
    save_comparison_grid_png(
        ranked,
        grid_png,
        max_items=min(6, len(ranked)),
        title=f"{cfg.get('name', 'recipe')} - Top Candidates ({'GPU' if use_gpu else 'CPU'})",
    )

    manifest = {
        "schema_version": 2,
        "recipe_name": cfg.get("name", "unnamed"),
        "base_recipe": cfg,
        "category": category,
        "search_space": [{"path": p, "min": lo, "max": hi} for p, lo, hi in space],
        "timing_sec": {
            "render": round(t_render, 3),
            "eval": round(t_eval, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
        "eval_status": evaluator.status(),
        "comparison_grid_png": os.path.abspath(grid_png),
        "candidates": ranked,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    manifest["manifest_path"] = os.path.abspath(manifest_path)
    return manifest


def crossover_presets(
    manifest_path: str,
    id_a: int,
    id_b: int,
    presets_dir: str,
    out_dir: str,
    alpha: float = 0.5,
    count: int = 6,
    jitter: float = 0.10,
    ref_path: str | None = None,
    positive_prompts: Sequence[str] | None = None,
    negative_prompts: Sequence[str] | None = None,
    category: str | None = None,
    seed: int = 101,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """Interpolate two liked candidates from a manifest and mutate around the blend."""
    with open(manifest_path, "r", encoding="utf-8") as fh:
        prev = json.load(fh)
    base_recipe = prev["base_recipe"]
    by_id = {int(c["id"]): c for c in prev["candidates"]}
    if int(id_a) not in by_id or int(id_b) not in by_id:
        raise KeyError(f"Candidate id not found in '{manifest_path}' (available: {sorted(by_id)})")

    pa = by_id[int(id_a)]["params"]
    pb = by_id[int(id_b)]["params"]
    bounds = {s["path"]: (float(s["min"]), float(s["max"])) for s in prev.get("search_space", [])}
    keys = sorted(set(pa.keys()) | set(pb.keys()))
    a_val = float(np.clip(alpha, 0.0, 1.0))

    rng = np.random.default_rng(int(seed))
    overrides_list: List[Dict[str, float]] = []
    for i in range(max(1, int(count))):
        mix_w = a_val if i == 0 else float(np.clip(rng.uniform(0.2, 0.8), 0.0, 1.0))
        child: Dict[str, float] = {}
        for k in keys:
            va = float(pa.get(k, pb.get(k, 0.0)))
            vb = float(pb.get(k, pa.get(k, 0.0)))
            v = (1.0 - mix_w) * va + mix_w * vb
            if k in bounds:
                lo, hi = bounds[k]
                if i > 0:
                    v += float(rng.normal(0.0, jitter * (hi - lo)))
                v = float(np.clip(v, lo, hi))
            child[k] = round(v, 5)
        overrides_list.append(child)

    return batch_mutate(
        base_recipe,
        presets_dir=presets_dir,
        out_dir=out_dir,
        count=len(overrides_list),
        ref_path=ref_path,
        positive_prompts=positive_prompts,
        negative_prompts=negative_prompts,
        category=category or str(prev.get("category", "sfx")),
        seed=seed,
        use_gpu=use_gpu,
        custom_overrides_list=overrides_list,
    )


def pin_candidate(manifest_path: str, candidate_id: int, out_recipe_path: str) -> Dict[str, Any]:
    """Save a selected candidate from a mutation/evolution manifest as a standalone v2 .data recipe."""
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    by_id = {int(c["id"]): c for c in manifest.get("candidates", [])}
    if int(candidate_id) not in by_id:
        raise KeyError(f"Candidate id {candidate_id} not found (available: {sorted(by_id)})")
    winner = by_id[int(candidate_id)]
    pinned = apply_dot_overrides(migrate_recipe(manifest["base_recipe"]), winner["params"])
    pinned["sample_rate"] = 44100
    os.makedirs(os.path.dirname(os.path.abspath(out_recipe_path)), exist_ok=True)
    with open(out_recipe_path, "w", encoding="utf-8") as fh:
        json.dump(pinned, fh, indent=2)
    return {
        "ok": True,
        "candidate_id": int(candidate_id),
        "score": winner.get("score"),
        "out_recipe_path": os.path.abspath(out_recipe_path),
    }


def evolve_recipe(
    recipe: Dict[str, Any],
    presets_dir: str,
    out_dir: str,
    trials: int = 24,
    ref_path: str | None = None,
    positive_prompts: Sequence[str] | None = None,
    negative_prompts: Sequence[str] | None = None,
    category: str = "sfx",
    seed: int = 42,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """Automatically optimize recipe parameters using Optuna CMA-ES (22.05k search -> 44.1k Top-3)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.perf_counter()
    cfg = migrate_recipe(recipe)
    os.makedirs(out_dir, exist_ok=True)
    space = build_search_space(cfg, spread=0.35)
    if not space:
        raise ValueError("No tunable numeric parameters found in recipe for evolution")

    eval_sr = 22050
    ref_audio, ref_sr = _load_ref_mono(ref_path)
    ref_eval = ref_audio
    if ref_audio is not None and ref_sr is not None and ref_sr != eval_sr:
        from scipy import signal as sp_sig

        g = math.gcd(ref_sr, eval_sr)
        ref_eval = sp_sig.resample_poly(ref_audio, eval_sr // g, ref_sr // g).astype(np.float32)

    evaluator = get_gpu_evaluator()
    base_seed = int(cfg.get("seed", 1337))

    def _objective(trial: optuna.Trial) -> float:
        overrides: Dict[str, float] = {}
        for path, lo, hi in space:
            overrides[path] = round(float(trial.suggest_float(path, lo, hi)), 5)
        try:
            audio, sr_c, _ = render_recipe(
                cfg,
                presets_dir,
                overrides=overrides,
                seed_override=base_seed,
                sample_rate_override=eval_sr,
            )
            res = evaluator.evaluate_candidates(
                [audio],
                sr=sr_c,
                category=category,
                audit_profile=cfg.get("audit_profile"),
                ref_audio=ref_eval,
                positive_prompts=positive_prompts,
                negative_prompts=negative_prompts,
                use_gpu=use_gpu,
            )[0]
            trial.set_user_attr("metrics", res)
            trial.set_user_attr("overrides", overrides)
            return float(res["score"])
        except Exception as exc:
            trial.set_user_attr("error", str(exc))
            return 0.0

    sampler = (
        optuna.samplers.CmaEsSampler(seed=int(seed))
        if len(space) >= 2
        else optuna.samplers.TPESampler(seed=int(seed))
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # Seed trial 0 with the baseline recipe values.
    study.enqueue_trial(_extract_current_vec(cfg, space))
    study.optimize(_objective, n_trials=max(3, int(trials)))

    completed = [tr for tr in study.trials if tr.value is not None and "overrides" in tr.user_attrs]
    completed.sort(key=lambda tr: float(tr.value or 0.0), reverse=True)

    # Re-render Top-3 at full 44.1 kHz resolution and save WAV + standalone .data recipes.
    top_entries: List[Dict[str, Any]] = []
    full_sr = 44100
    ref_full = ref_audio
    if ref_audio is not None and ref_sr is not None and ref_sr != full_sr:
        from scipy import signal as sp_sig

        g = math.gcd(ref_sr, full_sr)
        ref_full = sp_sig.resample_poly(ref_audio, full_sr // g, ref_sr // g).astype(np.float32)

    for rank_idx, tr in enumerate(completed[:3], start=1):
        overrides = dict(tr.user_attrs["overrides"])
        audio, sr_hi, _ = render_recipe(
            cfg,
            presets_dir,
            overrides=overrides,
            seed_override=base_seed,
            sample_rate_override=full_sr,
        )
        wav_p = os.path.join(out_dir, f"top_{rank_idx:02d}.wav")
        data_p = os.path.join(out_dir, f"top_{rank_idx:02d}.data")
        write_audio(wav_p, audio, sr_hi)
        pinned_cfg = apply_dot_overrides(copy.deepcopy(cfg), overrides)
        pinned_cfg["sample_rate"] = full_sr
        with open(data_p, "w", encoding="utf-8") as fh:
            json.dump(pinned_cfg, fh, indent=2)
        hi_metrics = evaluator.evaluate_candidates(
            [audio],
            sr=sr_hi,
            category=category,
            audit_profile=cfg.get("audit_profile"),
            ref_audio=ref_full,
            positive_prompts=positive_prompts,
            negative_prompts=negative_prompts,
            use_gpu=use_gpu,
        )[0]
        top_entries.append(
            {
                "id": rank_idx,
                "trial_number": tr.number,
                "wav_path": os.path.abspath(wav_p),
                "recipe_path": os.path.abspath(data_p),
                "sr": sr_hi,
                "params": overrides,
                **hi_metrics,
            }
        )

    grid_png = os.path.join(out_dir, "evolve_top3.png")
    if top_entries:
        save_comparison_grid_png(
            top_entries,
            grid_png,
            max_items=3,
            title=f"{cfg.get('name', 'recipe')} - Evolved Top-3 (44.1 kHz)",
        )

    manifest = {
        "schema_version": 2,
        "recipe_name": cfg.get("name", "unnamed"),
        "base_recipe": cfg,
        "category": category,
        "trials_completed": len(completed),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "eval_status": evaluator.status(),
        "search_space": [{"path": p, "min": lo, "max": hi} for p, lo, hi in space],
        "comparison_grid_png": os.path.abspath(grid_png) if top_entries else None,
        "candidates": top_entries,
    }
    manifest_path = os.path.join(out_dir, "evolve_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    manifest["manifest_path"] = os.path.abspath(manifest_path)
    return manifest
