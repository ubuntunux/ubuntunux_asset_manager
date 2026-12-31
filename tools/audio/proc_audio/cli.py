"""CLI for offline data-driven physical-modeling procedural audio generation and fine-tuning."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Set

import numpy as np

from .engines import ENGINE_REGISTRY, render_recipe
from .extractor import extract_modal_recipe, extract_vocal_recipe
from .io_ogg import read_audio, write_audio
from .mastering import audit_audio, compare_audio, measure_lufs
from .optimizer import fit_vocal_recipe

DEFAULT_PRESETS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "resources",
    "externals",
    "source_assets",
    "procedural_audio",
    "presets",
)


def _parse_value(raw: str) -> Any:
    raw_s = raw.strip()
    try:
        return json.loads(raw_s)
    except json.JSONDecodeError:
        return raw_s


def _parse_overrides(pairs: List[str] | None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not pairs:
        return out
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = _parse_value(v)
    return out


def _load_recipe(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_presets_dir(recipe_path: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    parent = os.path.dirname(os.path.dirname(os.path.abspath(recipe_path)))
    cand = os.path.join(parent, "presets")
    if os.path.isdir(cand):
        return cand
    return DEFAULT_PRESETS_DIR


def _format_audit_row(label: str, report: Dict[str, Any]) -> str:
    status = "OK" if report["ok"] else "WARN"
    seam = f"{report['loop_seam_ratio']:.4f}" if report["loop_seam_ratio"] is not None else "-"
    return (
        f"{label:32s} {status:4s}  {report['duration_s']:6.2f}s  "
        f"{report['channels']}ch  LUFS={report['lufs']:6.2f}  "
        f"PK={report['peak_db']:6.2f}dB  CEN={report['centroid_hz']:7.1f}Hz  "
        f"PER={report['periodicity']:.2f}  SEAM={seam}"
    )


def _cmd_render(args: argparse.Namespace) -> int:
    recipe_path = args.recipe
    presets_dir = _resolve_presets_dir(recipe_path, args.presets_dir)
    overrides = _parse_overrides(args.set)
    solo: Set[str] | None = set(args.solo) if args.solo else None
    mute: Set[str] | None = set(args.mute) if args.mute else None

    def _run_once() -> int:
        recipe = _load_recipe(recipe_path)
        stem = os.path.splitext(os.path.basename(recipe_path))[0]
        if args.variations and args.variations > 1:
            out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.out or recipe_path))
            os.makedirs(out_dir, exist_ok=True)
            base_seed = int(args.seed if args.seed is not None else recipe.get("seed", 1337))
            all_ok = True
            for i in range(args.variations):
                seed = base_seed + i * 97
                audio, sr, meta = render_recipe(
                    recipe, presets_dir, overrides=overrides, solo=solo, mute=mute, seed_override=seed
                )
                out_path = os.path.join(out_dir, f"{stem}_var{i+1:02d}.ogg")
                write_audio(out_path, audio, sr, ogg_quality=meta["ogg_quality"])
                rep = audit_audio(
                    out_path,
                    is_loop=meta["loop"],
                    target_lufs=meta["target_lufs"],
                    profile=meta.get("audit_profile"),
                )
                print(_format_audit_row(os.path.basename(out_path), rep))
                if not rep["ok"]:
                    all_ok = False
                    print(f"  warnings: {', '.join(rep['warnings'])}")
            return 0 if all_ok else 2

        audio, sr, meta = render_recipe(
            recipe,
            presets_dir,
            overrides=overrides,
            solo=solo,
            mute=mute,
            seed_override=args.seed,
        )
        out_path = args.out
        if not out_path:
            out_dir = args.out_dir or os.getcwd()
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{stem}.ogg")
        write_audio(out_path, audio, sr, ogg_quality=meta["ogg_quality"])
        rep = audit_audio(
            out_path,
            is_loop=meta["loop"],
            target_lufs=meta["target_lufs"],
            profile=meta.get("audit_profile"),
        )
        print(_format_audit_row(os.path.basename(out_path), rep))
        if not rep["ok"]:
            print(f"  warnings: {', '.join(rep['warnings'])}")
            return 2
        return 0

    if not args.watch:
        return _run_once()

    print(f"Watching '{recipe_path}' (Ctrl+C to stop)...")
    last_mtime = -1.0
    try:
        while True:
            cur_mtime = os.path.getmtime(recipe_path)
            if cur_mtime != last_mtime:
                last_mtime = cur_mtime
                try:
                    _run_once()
                except Exception as exc:
                    print(f"[watch error] {exc}", file=sys.stderr)
            time.sleep(0.35)
    except KeyboardInterrupt:
        return 0


def _cmd_render_all(args: argparse.Namespace) -> int:
    recipes = sorted(glob.glob(os.path.join(args.recipes_dir, "*.data")))
    if not recipes:
        print(f"No .data recipes found in '{args.recipes_dir}'", file=sys.stderr)
        return 1
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    all_ok = True
    for rpath in recipes:
        presets_dir = _resolve_presets_dir(rpath, args.presets_dir)
        recipe = _load_recipe(rpath)
        stem = os.path.splitext(os.path.basename(rpath))[0]
        audio, sr, meta = render_recipe(recipe, presets_dir)
        out_path = os.path.join(out_dir, f"{stem}.ogg")
        write_audio(out_path, audio, sr, ogg_quality=meta["ogg_quality"])
        rep = audit_audio(
            out_path,
            is_loop=meta["loop"],
            target_lufs=meta["target_lufs"],
            profile=meta.get("audit_profile"),
        )
        print(_format_audit_row(os.path.basename(out_path), rep))
        if not rep["ok"]:
            all_ok = False
            print(f"  warnings: {', '.join(rep['warnings'])}")
    return 0 if all_ok else 2


def _cmd_sweep(args: argparse.Namespace) -> int:
    recipe_path = args.recipe
    presets_dir = _resolve_presets_dir(recipe_path, args.presets_dir)
    recipe = _load_recipe(recipe_path)
    stem = os.path.splitext(os.path.basename(recipe_path))[0]
    param_name = args.param.split(".")[-1]
    raw_vals = [v.strip() for v in args.values.split(",") if v.strip()]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"Sweeping '{args.param}' on {stem}: {raw_vals}")
    all_ok = True
    for raw_v in raw_vals:
        val = _parse_value(raw_v)
        safe_v = str(val).replace(".", "p").replace("-", "m").replace(" ", "_")
        out_path = os.path.join(out_dir, f"{stem}_{param_name}_{safe_v}.ogg")
        audio, sr, meta = render_recipe(recipe, presets_dir, overrides={args.param: val})
        write_audio(out_path, audio, sr, ogg_quality=meta["ogg_quality"])
        rep = audit_audio(
            out_path,
            is_loop=meta["loop"],
            target_lufs=meta["target_lufs"],
            profile=meta.get("audit_profile"),
        )
        print(_format_audit_row(os.path.basename(out_path), rep))
        if not rep["ok"]:
            all_ok = False
            print(f"  warnings: {', '.join(rep['warnings'])}")
    return 0 if all_ok else 2


def _cmd_extract_modal(args: argparse.Namespace) -> int:
    recipe = extract_modal_recipe(args.ref_audio, args.out, num_modes=args.modes)
    n_modes = len(recipe["layers"][0]["params"]["modes"])
    has_res = len(recipe["layers"]) > 1
    res_info = f" + {len(recipe['layers'][1]['params']['bands'])} noise_env bands" if has_res else ""
    print(f"Extracted {n_modes} NNLS modal resonators{res_info} -> {args.out}")
    return 0


def _cmd_extract_vocal(args: argparse.Namespace) -> int:
    recipe = extract_vocal_recipe(args.ref_audio, args.out, num_keyframes=args.keyframes)
    n_kf = len(recipe["layers"][0]["params"]["tract_keyframes"])
    print(f"Extracted {n_kf} Kelly-Lochbaum keyframes -> {args.out}")
    return 0


def _cmd_fit_vocal(args: argparse.Namespace) -> int:
    presets_dir = _resolve_presets_dir(args.base or args.out, args.presets_dir)
    if not os.path.isdir(presets_dir):
        presets_dir = DEFAULT_PRESETS_DIR
    t0 = time.time()
    fitted, metrics = fit_vocal_recipe(
        ref_audio_path=args.ref_audio,
        out_data_path=args.out,
        presets_dir=presets_dir,
        base_recipe_path=args.base,
        maxiter=args.maxiter,
        popsize=args.popsize,
        seed=args.seed,
    )
    dt = time.time() - t0
    print(
        f"Fitted pure vocal_tract recipe -> {args.out} ({dt:.1f}s) | "
        f"score={metrics['similarity_score']}/100 mel_l1={metrics['mel_l1_db']}dB "
        f"per_ref={metrics['periodicity_ref']} per_cand={metrics['periodicity_cand']} "
        f"cen={metrics['centroid_ref_hz']}->{metrics['centroid_cand_hz']}Hz"
    )
    if args.out_ogg:
        audio, sr, meta = render_recipe(fitted, presets_dir, seed_override=args.seed)
        write_audio(args.out_ogg, audio, sr, ogg_quality=meta["ogg_quality"])
        rep = audit_audio(
            args.out_ogg,
            is_loop=meta["loop"],
            target_lufs=meta["target_lufs"],
            profile=meta.get("audit_profile"),
        )
        print(_format_audit_row(os.path.basename(args.out_ogg), rep))
        if not rep["ok"]:
            print(f"  warnings: {', '.join(rep['warnings'])}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    rep = compare_audio(args.ref_audio, args.cand_audio)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(
            f"COMPARE score={rep['similarity_score']:.1f}/100  "
            f"STFT_L1={rep['stft_l1_db']:.2f}dB  MEL_L1={rep['mel_l1_db']:.2f}dB  "
            f"ENV_CORR={rep['env_corr']:.3f}  "
            f"CEN={rep['centroid_ref_hz']:.1f}->{rep['centroid_cand_hz']:.1f}Hz (x{rep['centroid_ratio']:.2f})  "
            f"PER={rep['periodicity_ref']:.2f}->{rep['periodicity_cand']:.2f}"
        )
        print(f"  band_diff_db (cand - ref): {rep['band_diff_db']}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    rep = audit_audio(args.audio_file, is_loop=args.loop, profile=args.profile)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(_format_audit_row(os.path.basename(args.audio_file), rep))
        print(f"  bands: {rep['bands']}")
        print(
            f"  env_mod: low={rep['env_mod_low']} high={rep['env_mod_high']} "
            f"full={rep['env_mod_full']} low_vs_high={rep['low_vs_high_db']:+.1f}dB"
        )
        if rep["warnings"]:
            print(f"  warnings: {', '.join(rep['warnings'])}")
    return 0 if rep["ok"] else 2


def _run_self_test() -> int:
    sr = 44100
    print("Running proc_audio self-test...")
    with tempfile.TemporaryDirectory(prefix="proc_audio_selftest_") as td:
        # 1) libsndfile OGG & WAV round-trip.
        t = np.arange(sr, dtype=np.float64) / sr
        sine = (0.25 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)
        wav_path = os.path.join(td, "rt.wav")
        ogg_path = os.path.join(td, "rt.ogg")
        write_audio(wav_path, sine, sr)
        write_audio(ogg_path, sine, sr, ogg_quality=0.8)
        w_data, w_sr = read_audio(wav_path)
        o_data, o_sr = read_audio(ogg_path)
        assert w_sr == sr and o_sr == sr
        assert w_data.shape[0] == sr and o_data.shape[0] == sr
        max_wav_err = float(np.max(np.abs(w_data[:, 0] - sine)))
        assert max_wav_err < 1e-5
        print(f"  [PASS] libsndfile WAV/OGG round-trip (wav_err={max_wav_err:.2e})")

        # 2) LUFS accuracy check.
        sine_cal = (0.5 * np.sin(2.0 * math.pi * 1000.0 * t))[:, np.newaxis]
        lufs_val = measure_lufs(sine_cal, sr)
        assert -12.0 < lufs_val < -6.0
        print(f"  [PASS] LUFS metering (0.5pk 1kHz sine = {lufs_val:.2f} LUFS)")

        # 3) All 5 engines (fluid, fire, modal, noise_env, vocal_tract).
        presets_dir = os.path.join(td, "presets")
        os.makedirs(presets_dir, exist_ok=True)
        with open(os.path.join(presets_dir, "materials.data"), "w", encoding="utf-8") as f:
            json.dump(
                {"flint_stone": {"modes": [[820.0, 45.0, 1.0], [1640.0, 30.0, 0.7], [2810.0, 18.0, 0.5]]}},
                f,
            )
        with open(os.path.join(presets_dir, "spaces.data"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "close_dry": {"enabled": False, "distance_m": 0.0, "air_lpf_hz": 18000.0},
                    "outdoor_test": {
                        "enabled": True,
                        "distance_m": 2.0,
                        "air_lpf_hz": 12000.0,
                        "early_mix": 0.12,
                        "late_mix": 0.06,
                        "dry_mix": 1.0,
                        "rt60_sec": 0.45,
                        "damping_hz": 3000.0,
                    },
                },
                f,
            )

        for eng_name, dur, is_loop, ch, params, space, profile in (
            ("fluid", 3.0, True, 2, {"bubble_rate_hz": 650.0, "flow_bed_gain": 0.12}, "outdoor_test", None),
            ("fire", 3.0, True, 2, {"crackle_base_rate": 6.5, "cluster_branching": 0.65, "sizzle_rate_hz": 1.0}, "outdoor_test", "fire"),
            ("modal", 0.5, False, 1, {"material": "flint_stone", "debris_count": 3}, "close_dry", None),
            ("noise_env", 0.4, False, 1, {"bands": [[200.0, 1200.0, [[0.0, 0.0], [10.0, 1.0], [220.0, 0.0]]]]}, "close_dry", None),
            (
                "vocal_tract",
                0.8,
                False,
                1,
                {
                    "tract_length_cm": 19.0,
                    "amp_contour": [[0.0, 0.0], [0.15, 0.3], [0.35, 1.0], [0.55, 0.25], [0.75, 0.95], [1.0, 0.0]],
                    "subharmonic_amt": 0.56,
                    "jitter_pct": 11.5,
                    "shimmer_pct": 16.5,
                    "ventricular_depth": 0.44,
                    "rasp_noise_amt": 0.34,
                    "biphonation_amt": 0.24,
                    "chest_mix": 0.72,
                },
                "outdoor_test",
                "vocal_growl",
            ),
        ):
            assert eng_name in ENGINE_REGISTRY
            recipe = {
                "name": f"test_{eng_name}",
                "audit_profile": profile,
                "sample_rate": sr,
                "channels": ch,
                "duration_sec": dur,
                "loop": is_loop,
                "loop_config": {"warmup_sec": 0.6, "xfade_sec": 0.5} if is_loop else {},
                "target_lufs": -22.0 if is_loop else -16.0,
                "post": {"hpf_hz": 80.0} if eng_name == "fire" else {"hpf_hz": 45.0, "lpf_hz": 1650.0, "tilt_db": -3.5} if eng_name == "vocal_tract" else {},
                "space": {"preset": space},
                "layers": [{"name": "main", "engine": eng_name, "params": params}],
            }
            audio, out_sr, meta = render_recipe(recipe, presets_dir)
            out_p = os.path.join(td, f"test_{eng_name}.ogg")
            write_audio(out_p, audio, out_sr)
            rep = audit_audio(out_p, is_loop=is_loop, target_lufs=meta["target_lufs"], profile=profile)
            assert rep["ok"], f"Engine '{eng_name}' failed audit: {rep}"
            print(f"  [PASS] engine={eng_name:11s} -> {_format_audit_row(eng_name, rep)}")

        # 4) Extractors + compare sanity check.
        syn_modal = (
            np.sin(2.0 * math.pi * 620.0 * t[: sr // 2]) * np.exp(-t[: sr // 2] * 14.0)
            + 0.6 * np.sin(2.0 * math.pi * 1490.0 * t[: sr // 2]) * np.exp(-t[: sr // 2] * 22.0)
        ).astype(np.float32)
        sm_wav = os.path.join(td, "syn_modal.wav")
        sm_data = os.path.join(td, "syn_modal.data")
        write_audio(sm_wav, syn_modal, sr)
        m_rec = extract_modal_recipe(sm_wav, sm_data, num_modes=12)
        assert len(m_rec["layers"][0]["params"]["modes"]) >= 2
        self_cmp = compare_audio(sm_wav, sm_wav)
        assert self_cmp["similarity_score"] >= 99.0, f"Self-compare failed: {self_cmp}"
        print(f"  [PASS] extract_modal ({len(m_rec['layers'][0]['params']['modes'])} modes) & compare (self={self_cmp['similarity_score']})")

        # Confirm perceptual critic catches synthetic wind-buffeting fire defect.
        t_long = np.arange(sr * 2, dtype=np.float64) / sr
        bad_fire = (0.3 * np.sin(2.0 * math.pi * 100.0 * t_long) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 6.0 * t_long))).astype(np.float32)
        bf_wav = os.path.join(td, "bad_fire.wav")
        write_audio(bf_wav, bad_fire, sr)
        bf_rep = audit_audio(bf_wav, profile="fire")
        assert any("wind_buffeting" in w for w in bf_rep["warnings"]), f"Critic missed wind_buffeting: {bf_rep}"
        print("  [PASS] perceptual critic flags wind_buffeting")

        syn_vocal = (
            0.4 * np.sin(2.0 * math.pi * 140.0 * t[: sr // 2])
            + 0.25 * np.sin(2.0 * math.pi * 280.0 * t[: sr // 2])
            + 0.15 * np.sin(2.0 * math.pi * 560.0 * t[: sr // 2])
        ).astype(np.float32)
        sv_wav = os.path.join(td, "syn_vocal.wav")
        sv_data = os.path.join(td, "syn_vocal.data")
        write_audio(sv_wav, syn_vocal, sr)
        v_rec = extract_vocal_recipe(sv_wav, sv_data, num_keyframes=4)
        assert len(v_rec["layers"][0]["params"]["tract_keyframes"]) == 4
        print("  [PASS] extract_vocal (4 keyframes)")

    print("All self-tests PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proc_audio",
        description="Offline data-driven physical-modeling procedural audio pipeline.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run internal pipeline self-tests")
    sub = parser.add_subparsers(dest="cmd")

    p_render = sub.add_parser("render", help="Render a single .data recipe")
    p_render.add_argument("recipe")
    p_render.add_argument("--out", default=None)
    p_render.add_argument("--out-dir", default=None)
    p_render.add_argument("--presets-dir", default=None)
    p_render.add_argument("--set", action="append", default=[], help="Override dotted path (e.g. layers.0.params.size_scale=1.2)")
    p_render.add_argument("--solo", action="append", default=[])
    p_render.add_argument("--mute", action="append", default=[])
    p_render.add_argument("--seed", type=int, default=None)
    p_render.add_argument("--variations", type=int, default=1)
    p_render.add_argument("--watch", action="store_true")
    p_render.set_defaults(func=_cmd_render)

    p_all = sub.add_parser("render-all", help="Render all .data recipes in a directory")
    p_all.add_argument("recipes_dir")
    p_all.add_argument("--out-dir", required=True)
    p_all.add_argument("--presets-dir", default=None)
    p_all.set_defaults(func=_cmd_render_all)

    p_sweep = sub.add_parser("sweep", help="Sweep one dotted parameter across multiple values")
    p_sweep.add_argument("recipe")
    p_sweep.add_argument("--param", required=True)
    p_sweep.add_argument("--values", required=True)
    p_sweep.add_argument("--out-dir", required=True)
    p_sweep.add_argument("--presets-dir", default=None)
    p_sweep.set_defaults(func=_cmd_sweep)

    p_em = sub.add_parser("extract-modal", help="Extract pure NNLS modal + noise_env recipe from a reference recording")
    p_em.add_argument("ref_audio")
    p_em.add_argument("--out", required=True)
    p_em.add_argument("--modes", type=int, default=32)
    p_em.set_defaults(func=_cmd_extract_modal)

    p_ev = sub.add_parser("extract-vocal", help="Extract pure Kelly-Lochbaum vocal recipe from a reference recording")
    p_ev.add_argument("ref_audio")
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--keyframes", type=int, default=5)
    p_ev.set_defaults(func=_cmd_extract_vocal)

    p_fv = sub.add_parser("fit-vocal", help="Fit pure vocal_tract parameters to a reference recording via differential evolution")
    p_fv.add_argument("ref_audio")
    p_fv.add_argument("--out", required=True)
    p_fv.add_argument("--base", default=None)
    p_fv.add_argument("--out-ogg", default=None)
    p_fv.add_argument("--presets-dir", default=None)
    p_fv.add_argument("--maxiter", type=int, default=18)
    p_fv.add_argument("--popsize", type=int, default=6)
    p_fv.add_argument("--seed", type=int, default=42)
    p_fv.set_defaults(func=_cmd_fit_vocal)

    p_cmp = sub.add_parser("compare", help="Compare two audio files with STFT/Mel/band/envelope/periodicity metrics")
    p_cmp.add_argument("ref_audio")
    p_cmp.add_argument("cand_audio")
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_aud = sub.add_parser("audit", help="Audit an audio file and report acoustic + perceptual metrics")
    p_aud.add_argument("audio_file")
    p_aud.add_argument("--loop", action="store_true")
    p_aud.add_argument("--profile", default=None, choices=["fire", "vocal_growl"])
    p_aud.add_argument("--json", action="store_true")
    p_aud.set_defaults(func=_cmd_audit)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _run_self_test()
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))
