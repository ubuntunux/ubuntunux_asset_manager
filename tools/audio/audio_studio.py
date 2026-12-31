#!/usr/bin/env python3
"""Unified StoneAge Procedural Audio Studio v2 CLI (SC NRT + Physical Models + GPU Eval + Promote)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.audio.proc_audio.diagnostics import save_diagnostic_png
from tools.audio.proc_audio.engines import ENGINE_REGISTRY, migrate_recipe, render_recipe_with_stems
from tools.audio.proc_audio.evolution import batch_mutate, crossover_presets, evolve_recipe, pin_candidate
from tools.audio.proc_audio.gpu_eval import get_gpu_evaluator
from tools.audio.proc_audio.io_ogg import read_audio, write_audio
from tools.audio.proc_audio.mastering import (
    PEDALBOARD_PRESETS,
    apply_post_fx,
    audit_audio,
    make_seamless_loop,
    master_audio,
)
from tools.audio.proc_audio.promote import CATEGORY_TARGETS, promote_audio
from tools.audio.proc_audio.sc_backend import compile_sc_defs, lint_sc_source, render_sc_batch
from tools.audio.proc_audio.textures import apply_texture_chain, list_micro_ir_presets
from tools.audio.sc_pipeline import critique_audio

DEFAULT_PRESETS_DIR = os.path.join(
    _REPO_ROOT, "resources", "externals", "source_assets", "procedural_audio", "presets"
)


def _parse_kv_pairs(items: List[str] | None, as_float: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected key=value, got '{item}'")
        k, v = item.split("=", 1)
        if as_float:
            out[k.strip()] = float(v.strip())
        else:
            raw = v.strip()
            try:
                out[k.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                out[k.strip()] = raw
    return out


def _resolve_presets_dir(recipe_path: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    parent = os.path.dirname(os.path.dirname(os.path.abspath(recipe_path)))
    cand = os.path.join(parent, "presets")
    return cand if os.path.isdir(cand) else DEFAULT_PRESETS_DIR


def _load_recipe(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return migrate_recipe(json.load(fh))


def _cmd_doctor(_args: argparse.Namespace) -> int:
    info: Dict[str, Any] = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "sclang": shutil.which("sclang"),
        "scsynth": shutil.which("scsynth"),
        "engines": sorted(ENGINE_REGISTRY.keys()),
        "micro_ir_presets": list_micro_ir_presets(),
        "pedalboard_presets": sorted(PEDALBOARD_PRESETS.keys()),
    }
    packages: Dict[str, str | None] = {}
    for mod in ("numpy", "scipy", "numba", "matplotlib", "pedalboard", "optuna", "cmaes", "transformers", "auraloss", "torch", "torchaudio", "mcp"):
        try:
            m = __import__(mod)
            packages[mod] = str(getattr(m, "__version__", "installed"))
        except Exception:
            packages[mod] = None
    info["packages"] = packages
    info["gpu_eval"] = get_gpu_evaluator().status()
    print(json.dumps(info, indent=2))
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    with open(args.scd_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    res = lint_sc_source(src, category=args.category, strict_layers=args.strict_layers)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 2


def _cmd_render(args: argparse.Namespace) -> int:
    target = args.recipe_or_scd
    macros = _parse_kv_pairs(args.macro, as_float=True)
    overrides = _parse_kv_pairs(args.set, as_float=False)
    solo = set(args.solo) if args.solo else None
    mute = set(args.mute) if args.mute else None

    if target.lower().endswith(".scd"):
        recipe: Dict[str, Any] = {
            "schema_version": 2,
            "name": os.path.splitext(os.path.basename(target))[0],
            "sample_rate": 44100,
            "channels": 2 if args.category == "ambient" else 1,
            "duration_sec": float(args.duration),
            "target_lufs": float(CATEGORY_TARGETS[args.category]["target_lufs"]),
            "layers": [
                {
                    "name": "sc_main",
                    "engine": "sc_nrt",
                    "params": {"scd_path": target, "synthdef": args.synthdef, "lint_category": args.category},
                }
            ],
        }
        presets_dir = DEFAULT_PRESETS_DIR
    else:
        recipe = _load_recipe(target)
        presets_dir = _resolve_presets_dir(target, args.presets_dir)

    def _run_once() -> int:
        t0 = time.perf_counter()
        audio, sr, meta, stems = render_recipe_with_stems(
            recipe,
            presets_dir,
            overrides=overrides,
            macros=macros,
            solo=solo,
            mute=mute,
            seed_override=args.seed,
        )
        out_path = args.out
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        write_audio(out_path, audio, sr, ogg_quality=meta["ogg_quality"])
        stem_paths: Dict[str, str] = {}
        if args.stems_dir:
            os.makedirs(args.stems_dir, exist_ok=True)
            for sname, sbuf in stems.items():
                sp = os.path.join(args.stems_dir, f"stem_{sname}.wav")
                write_audio(sp, sbuf, sr)
                stem_paths[sname] = os.path.abspath(sp)

        rep = critique_audio(out_path, category=args.category, is_loop=meta["loop"])
        diag_path = None
        if args.diag_png:
            diag_path = save_diagnostic_png(out_path, args.diag_png, report=rep.to_dict(), title=meta["name"])
        payload = {
            "ok": rep.ok,
            "out": os.path.abspath(out_path),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "stems": stem_paths,
            "diag_png": diag_path,
            "critique": rep.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0 if rep.ok else 2

    if not args.watch:
        return _run_once()
    last_mtime = -1.0
    print(f"Watching '{target}' (Ctrl+C to stop)...", file=sys.stderr)
    try:
        while True:
            cur = os.path.getmtime(target)
            if cur != last_mtime:
                last_mtime = cur
                try:
                    _run_once()
                except Exception as exc:
                    print(f"[watch error] {exc}", file=sys.stderr)
            time.sleep(0.35)
    except KeyboardInterrupt:
        return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    rep = critique_audio(
        args.audio_path,
        category=args.category,
        is_loop=args.loop,
        ref_path=args.ref,
        allow_tonal=args.allow_tonal,
    )
    payload = rep.to_dict()
    if args.gpu and (args.prompt or args.ref):
        data, sr = read_audio(args.audio_path)
        ref_m = None
        if args.ref:
            rdata, _ = read_audio(args.ref)
            ref_m = np.mean(rdata.astype(np.float32), axis=1) if rdata.ndim == 2 else rdata.astype(np.float32)
        gpu_res = get_gpu_evaluator().evaluate_candidates(
            [data],
            sr=sr,
            category=args.category,
            ref_audio=ref_m,
            positive_prompts=args.prompt or None,
            negative_prompts=args.neg_prompt or None,
            use_gpu=True,
        )[0]
        payload["gpu_eval"] = gpu_res
        payload["clap_contrastive"] = gpu_res.get("clap_contrastive")
        payload["score"] = gpu_res.get("score")
    if args.diag_png:
        payload["diag_png"] = save_diagnostic_png(
            args.audio_path,
            args.diag_png,
            report=payload,
            ref_path=args.ref,
        )
    print(json.dumps(payload, indent=2) if args.json or args.gpu else rep.format_text())
    return 0 if rep.ok else 2


def _cmd_mutate(args: argparse.Namespace) -> int:
    recipe = _load_recipe(args.recipe)
    presets_dir = _resolve_presets_dir(args.recipe, args.presets_dir)
    manifest = batch_mutate(
        recipe,
        presets_dir=presets_dir,
        out_dir=args.out_dir,
        count=args.count,
        spread=args.spread,
        ref_path=args.ref,
        positive_prompts=args.prompt or None,
        negative_prompts=args.neg_prompt or None,
        category=args.category,
        seed=args.seed,
        use_gpu=not args.no_gpu,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "base_recipe"}, indent=2))
    return 0


def _cmd_crossover(args: argparse.Namespace) -> int:
    with open(args.manifest, "r", encoding="utf-8") as fh:
        prev = json.load(fh)
    presets_dir = args.presets_dir or DEFAULT_PRESETS_DIR
    manifest = crossover_presets(
        args.manifest,
        id_a=args.a,
        id_b=args.b,
        presets_dir=presets_dir,
        out_dir=args.out_dir,
        alpha=args.alpha,
        count=args.count,
        jitter=args.jitter,
        ref_path=args.ref,
        positive_prompts=args.prompt or None,
        category=args.category or prev.get("category", "sfx"),
        seed=args.seed,
        use_gpu=not args.no_gpu,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "base_recipe"}, indent=2))
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    res = pin_candidate(args.manifest, candidate_id=args.id, out_recipe_path=args.out_recipe)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    recipe = _load_recipe(args.recipe)
    presets_dir = _resolve_presets_dir(args.recipe, args.presets_dir)
    manifest = evolve_recipe(
        recipe,
        presets_dir=presets_dir,
        out_dir=args.out_dir,
        trials=args.trials,
        ref_path=args.ref,
        positive_prompts=args.prompt or None,
        negative_prompts=args.neg_prompt or None,
        category=args.category,
        seed=args.seed,
        use_gpu=not args.no_gpu,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "base_recipe"}, indent=2))
    return 0


def _blend_external_layers(
    base: np.ndarray,
    sr: int,
    layer_paths: List[str],
    layer_gain_db: float,
) -> np.ndarray:
    """Blend optional Gemini TTS / CC0 real-recording layers onto a base render."""
    if not layer_paths:
        return base
    import math
    from scipy import signal as sp_sig

    gain = 10.0 ** (layer_gain_db / 20.0)
    out = base.astype(np.float64)
    if out.ndim == 1:
        out = out[:, np.newaxis]
    target_ch = out.shape[1]
    for lp in layer_paths:
        lay, lsr = read_audio(lp)
        arr = lay.astype(np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if lsr != sr:
            g = math.gcd(int(lsr), int(sr))
            arr = sp_sig.resample_poly(arr, int(sr) // g, int(lsr) // g, axis=0)
        if arr.shape[1] != target_ch:
            arr = np.mean(arr, axis=1, keepdims=True) if target_ch == 1 else np.repeat(arr[:, :1], target_ch, axis=1)
        if arr.shape[0] > out.shape[0]:
            pad = np.zeros((arr.shape[0] - out.shape[0], target_ch), dtype=np.float64)
            out = np.concatenate([out, pad], axis=0)
        out[: arr.shape[0]] += arr * gain
    return out


def _cmd_master(args: argparse.Namespace) -> int:
    audio, sr = read_audio(args.in_wav)
    ext_layers = ([args.voice_layer] if args.voice_layer else []) + list(args.cc0_layer or [])
    if ext_layers:
        audio = _blend_external_layers(audio, sr, ext_layers, float(args.layer_gain_db))
    if args.texture:
        audio = apply_texture_chain(audio, sr, {"micro_ir": args.texture, "wet_mix": args.texture_wet})
    post_cfg: Dict[str, Any] = {}
    if args.pedalboard_preset:
        post_cfg["pedalboard"] = args.pedalboard_preset
    audio = apply_post_fx(audio, sr, post_cfg=post_cfg, is_loop=args.loop)
    if args.loop and args.xfade_sec > 0.0:
        loop_sec = max(0.1, (audio.shape[0] / sr) - args.xfade_sec)
        audio = make_seamless_loop(audio, sr, warmup_sec=0.0, loop_sec=loop_sec, xfade_sec=args.xfade_sec)
    target_lufs = float(args.target_lufs if args.target_lufs is not None else CATEGORY_TARGETS[args.category]["target_lufs"])
    audio = master_audio(audio, sr, target_lufs=target_lufs, peak_limit_db=args.peak_db)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_audio(args.out, audio, sr, ogg_quality=args.ogg_quality)
    rep = audit_audio(args.out, is_loop=args.loop, target_lufs=target_lufs)
    print(json.dumps({"ok": rep["ok"], "out": os.path.abspath(args.out), "audit": rep}, indent=2))
    return 0 if rep["ok"] else 2


def _cmd_promote(args: argparse.Namespace) -> int:
    res = promote_audio(
        src_audio=args.in_audio,
        rel_sound_path=args.rel_path,
        category=args.category,
        is_loop=args.loop,
        target_lufs=args.target_lufs,
        bank_rel_path=args.bank,
        update_manifest=not args.no_manifest,
        audit_profile=args.profile,
        force=args.force,
        dry_run=args.dry_run,
        project_root=args.project_root,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 2


def _run_self_test() -> int:
    print("==> StoneAge Audio Studio v2 self-test")
    # 1. SC static linter negative checks
    bad_var = '(\nvar a = 1;\na = 2;\nvar b = 3;\nOut.ar(0, b);\n)'
    r1 = lint_sc_source(bad_var, category="sfx")
    assert not r1["ok"] and any("var_not_at_top" in e for e in r1["errors"]), f"Expected var_not_at_top, got {r1}"
    bad_rev = 'SynthDef(\\x, { |out=0| Out.ar(out, FreeVerb2.ar(PinkNoise.ar(0.1), PinkNoise.ar(0.1))); })'
    r2 = lint_sc_source(bad_rev, category="creature")
    assert not r2["ok"] and any("reverb_in_3d_oneshot" in e for e in r2["errors"]), f"Expected reverb error, got {r2}"
    print("  [PASS] SC static linter blocks misplaced var & 3D reverb")

    with tempfile.TemporaryDirectory(prefix="audio_studio_selftest_") as td:
        # 2. Cached SynthDef compile + fast scsynth -N batch render
        scd_p = os.path.join(td, "test_layers.scd")
        with open(scd_p, "w", encoding="utf-8") as fh:
            fh.write(
                """(
var defGrowl;
defGrowl = SynthDef(\\testGrowl, { |out=0, dur=0.5, f0=85, grit=0.4, seed=101|
    var env, mod, body, air, sig;
    RandSeed.ir(1, seed);
    env = EnvGen.kr(Env([0, 1, 0.7, 0], [dur * 0.1, dur * 0.5, dur * 0.4], [2, 0, -3]), doneAction: 2);
    mod = LFNoise2.kr(9).range(0.92, 1.08);
    body = Gendy1.ar(2, 3, 1, 1, f0 * 0.7 * mod, f0 * 1.4 * mod, 0.4, 0.4) * 0.5;
    body = BPF.ar(body, 320 * mod, 0.55) * 1.6;
    air = BPF.ar(PinkNoise.ar(grit) + (Crackle.ar(1.78) * grit * 0.25), 950 * mod, 0.65);
    sig = LeakDC.ar((body + air) * env);
    sig = (sig * 1.6).tanh * 0.65;
    Out.ar(out, sig);
});
[defGrowl];
)
"""
            )
        t0 = time.perf_counter()
        m1 = compile_sc_defs(scd_p, cache_dir=os.path.join(td, "sc_cache"))
        dt_cold = time.perf_counter() - t0
        t1 = time.perf_counter()
        m2 = compile_sc_defs(scd_p, cache_dir=os.path.join(td, "sc_cache"))
        dt_warm = time.perf_counter() - t1
        assert not m1["cache_hit"] and m2["cache_hit"]
        compiled = m2["defs"]["testGrowl"]

        jobs = [
            {"out_wav": os.path.join(td, f"b_{i}.wav"), "duration_sec": 0.5, "sr": 44100, "channels": 1, "args": {"f0": 70.0 + i * 5.0, "grit": 0.35}, "seed": 200 + i}
            for i in range(8)
        ]
        tb = time.perf_counter()
        batch_res = render_sc_batch(compiled, jobs)
        dt_batch = time.perf_counter() - tb
        assert all(r["ok"] for r in batch_res), f"Batch render failed: {batch_res}"
        print(f"  [PASS] SC cache & scsynth -N batch (cold={dt_cold:.2f}s, warm={dt_warm*1000:.1f}ms, 8x render={dt_batch:.2f}s)")

        # 3. Hybrid recipe (sc_nrt + noise_env + macros + Micro-IR + pedalboard + stems + PNG)
        hybrid_recipe: Dict[str, Any] = {
            "schema_version": 2,
            "name": "selftest_hybrid",
            "audit_profile": "vocal_growl",
            "sample_rate": 44100,
            "channels": 1,
            "duration_sec": 0.65,
            "loop": False,
            "target_lufs": -16.0,
            "peak_limit_db": -1.5,
            "seed": 4401,
            "macros": {
                "size": [{"target": "layers.0.params.args.f0", "min": 120.0, "max": 60.0}]
            },
            "texture": {"micro_ir": "chest_cavity", "wet_mix": 0.30, "sub_dry_hz": 140.0},
            "post": {"pedalboard": "creature", "dc_block": True, "lpf_hz": 2200.0},
            "tune_bounds": {
                "layers.0.params.args.f0": [65.0, 125.0],
                "layers.0.params.args.grit": [0.2, 0.75],
            },
            "layers": [
                {
                    "name": "sc_throat",
                    "engine": "sc_nrt",
                    "gain_db": 0.0,
                    "params": {"scd_path": scd_p, "synthdef": "testGrowl", "cache_dir": os.path.join(td, "sc_cache"), "args": {"f0": 88.0, "grit": 0.4}},
                },
                {
                    "name": "sub_breath",
                    "engine": "noise_env",
                    "gain_db": -9.0,
                    "params": {"bands": [[120.0, 620.0, [[0.0, 0.0], [80.0, 1.0], [580.0, 0.0]]]]},
                },
            ],
        }
        audio, sr, meta, stems = render_recipe_with_stems(
            hybrid_recipe, DEFAULT_PRESETS_DIR, macros={"size": 0.5}
        )
        assert set(stems.keys()) == {"sc_throat", "sub_breath"}
        hyb_wav = os.path.join(td, "hybrid.wav")
        write_audio(hyb_wav, audio, sr)
        rep = critique_audio(hyb_wav, category="creature")
        diag_png = save_diagnostic_png(hyb_wav, os.path.join(td, "diag.png"), report=rep.to_dict())
        assert os.path.isfile(diag_png) and os.path.getsize(diag_png) > 5000
        print(f"  [PASS] Hybrid recipe + Micro-IR + pedalboard + stems + PNG (ok={rep.ok}, lufs={rep.lufs:.1f})")

        # 4. GPU evaluator + mutate + crossover + quick evolve
        ev = get_gpu_evaluator()
        st = ev.status()
        print(f"  [INFO] GPU eval status: device={st['device']}, gpu={st['gpu_name']}, auraloss={st['auraloss_available']}")
        mut = batch_mutate(
            hybrid_recipe,
            presets_dir=DEFAULT_PRESETS_DIR,
            out_dir=os.path.join(td, "mut"),
            count=4,
            ref_path=hyb_wav,
            category="creature",
            use_gpu=st["torch_available"],
        )
        assert len(mut["candidates"]) == 4 and os.path.isfile(mut["comparison_grid_png"])
        cx = crossover_presets(
            mut["manifest_path"],
            id_a=0,
            id_b=1,
            presets_dir=DEFAULT_PRESETS_DIR,
            out_dir=os.path.join(td, "cx"),
            count=2,
            ref_path=hyb_wav,
            use_gpu=st["torch_available"],
        )
        assert len(cx["candidates"]) == 2
        evo = evolve_recipe(
            hybrid_recipe,
            presets_dir=DEFAULT_PRESETS_DIR,
            out_dir=os.path.join(td, "evo"),
            trials=5,
            ref_path=hyb_wav,
            category="creature",
            use_gpu=st["torch_available"],
        )
        assert len(evo["candidates"]) == 3
        print(f"  [PASS] mutate + crossover + evolve (top1 score={evo['candidates'][0]['score']})")

        # 5. Promote dry-run gate
        prom = promote_audio(
            hyb_wav,
            rel_sound_path="dino/_selftest_dummy.ogg",
            category="creature",
            dry_run=True,
            update_manifest=False,
        )
        assert prom["ok"] and prom["dry_run"] and not prom["promoted"] and prom["channels"] == 1
        print("  [PASS] promote dry-run gate verified (1ch 44.1kHz OGG post-audit OK)")

    print("AUDIO STUDIO V2 SELF-TEST PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audio_studio", description="StoneAge Procedural Audio Studio v2")
    p.add_argument("--self-test", action="store_true")
    sub = p.add_subparsers(dest="cmd")

    pd = sub.add_parser("doctor")
    pd.set_defaults(func=_cmd_doctor)

    pl = sub.add_parser("lint")
    pl.add_argument("scd_path")
    pl.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pl.add_argument("--strict-layers", action="store_true")
    pl.set_defaults(func=_cmd_lint)

    pr = sub.add_parser("render")
    pr.add_argument("recipe_or_scd")
    pr.add_argument("--out", required=True)
    pr.add_argument("--presets-dir", default=None)
    pr.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pr.add_argument("--duration", type=float, default=1.2)
    pr.add_argument("--synthdef", default=None)
    pr.add_argument("--macro", action="append", default=[])
    pr.add_argument("--set", action="append", default=[])
    pr.add_argument("--solo", action="append", default=[])
    pr.add_argument("--mute", action="append", default=[])
    pr.add_argument("--seed", type=int, default=None)
    pr.add_argument("--stems-dir", default=None)
    pr.add_argument("--diag-png", default=None)
    pr.add_argument("--watch", action="store_true")
    pr.set_defaults(func=_cmd_render)

    pa = sub.add_parser("analyze")
    pa.add_argument("audio_path")
    pa.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pa.add_argument("--loop", action="store_true")
    pa.add_argument("--ref", default=None)
    pa.add_argument("--prompt", action="append", default=[])
    pa.add_argument("--neg-prompt", action="append", default=[])
    pa.add_argument("--gpu", action="store_true")
    pa.add_argument("--allow-tonal", action="store_true", default=None)
    pa.add_argument("--diag-png", default=None)
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=_cmd_analyze)

    pm = sub.add_parser("mutate")
    pm.add_argument("recipe")
    pm.add_argument("--out-dir", required=True)
    pm.add_argument("--presets-dir", default=None)
    pm.add_argument("--count", type=int, default=12)
    pm.add_argument("--spread", type=float, default=0.25)
    pm.add_argument("--ref", default=None)
    pm.add_argument("--prompt", action="append", default=[])
    pm.add_argument("--neg-prompt", action="append", default=[])
    pm.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--no-gpu", action="store_true")
    pm.set_defaults(func=_cmd_mutate)

    pc = sub.add_parser("crossover")
    pc.add_argument("manifest")
    pc.add_argument("--a", type=int, required=True)
    pc.add_argument("--b", type=int, required=True)
    pc.add_argument("--out-dir", required=True)
    pc.add_argument("--presets-dir", default=None)
    pc.add_argument("--alpha", type=float, default=0.5)
    pc.add_argument("--count", type=int, default=6)
    pc.add_argument("--jitter", type=float, default=0.10)
    pc.add_argument("--ref", default=None)
    pc.add_argument("--prompt", action="append", default=[])
    pc.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default=None)
    pc.add_argument("--seed", type=int, default=101)
    pc.add_argument("--no-gpu", action="store_true")
    pc.set_defaults(func=_cmd_crossover)

    pp = sub.add_parser("pin")
    pp.add_argument("manifest")
    pp.add_argument("--id", type=int, required=True)
    pp.add_argument("--out-recipe", required=True)
    pp.set_defaults(func=_cmd_pin)

    pe = sub.add_parser("evolve")
    pe.add_argument("recipe")
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--presets-dir", default=None)
    pe.add_argument("--trials", type=int, default=24)
    pe.add_argument("--ref", default=None)
    pe.add_argument("--prompt", action="append", default=[])
    pe.add_argument("--neg-prompt", action="append", default=[])
    pe.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--no-gpu", action="store_true")
    pe.set_defaults(func=_cmd_evolve)

    pma = sub.add_parser("master")
    pma.add_argument("--in-wav", required=True)
    pma.add_argument("--out", required=True)
    pma.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    pma.add_argument("--loop", action="store_true")
    pma.add_argument("--xfade-sec", type=float, default=0.0)
    pma.add_argument("--texture", default=None, choices=list_micro_ir_presets())
    pma.add_argument("--texture-wet", type=float, default=0.32)
    pma.add_argument("--pedalboard-preset", default=None, choices=sorted(PEDALBOARD_PRESETS))
    pma.add_argument("--target-lufs", type=float, default=None)
    pma.add_argument("--peak-db", type=float, default=-1.5)
    pma.add_argument("--ogg-quality", type=float, default=0.82)
    pma.add_argument("--voice-layer", default=None, help="Optional Gemini TTS / vocal WAV/OGG layer to blend.")
    pma.add_argument("--cc0-layer", action="append", default=[], help="Optional CC0 real-layer WAV/OGG file(s) to blend.")
    pma.add_argument("--layer-gain-db", type=float, default=-3.0, help="Gain (dB) applied to blended external layers.")
    pma.set_defaults(func=_cmd_master)

    ppro = sub.add_parser("promote")
    ppro.add_argument("in_audio")
    ppro.add_argument("--project-root", default=None, help="Project root (resolves asset_layer.json assets/audio/).")
    ppro.add_argument("--rel-path", required=True)
    ppro.add_argument("--category", choices=sorted(CATEGORY_TARGETS), default="sfx")
    ppro.add_argument("--loop", action="store_true")
    ppro.add_argument("--target-lufs", type=float, default=None)
    ppro.add_argument("--bank", default=None)
    ppro.add_argument("--profile", default=None, choices=["fire", "vocal_growl"])
    ppro.add_argument("--no-manifest", action="store_true")
    ppro.add_argument("--force", action="store_true")
    ppro.add_argument("--dry-run", action="store_true")
    ppro.set_defaults(func=_cmd_promote)

    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
