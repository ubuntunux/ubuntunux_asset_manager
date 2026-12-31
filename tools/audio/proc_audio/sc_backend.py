"""SuperCollider static linter, cached SynthDef compiler, and fast binary OSC scsynth -N runner."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
DEFAULT_CACHE_ROOT = os.path.join(REPO_ROOT, "tmp", "audio_studio", ".sc_cache")

SC_ERROR_PATTERN = re.compile(r"(?:ERROR:|Parse error|PrimitiveFailedError|FAILURE IN SERVER)")
_CATEGORIES_3D_DRY = frozenset({"creature", "vocal", "sfx"})
_REVERB_UGENS = re.compile(r"\b(?:FreeVerb2|FreeVerb|GVerb)\b")
_RAW_OSC_UGENS = re.compile(r"\b(?:SinOsc|Saw|Pulse|WhiteNoise)\b")
_ORGANIC_UGENS = re.compile(
    r"\b(?:LFNoise0|LFNoise1|LFNoise2|Gendy1|Gendy2|Gendy3|Crackle|LatoocarfianN|"
    r"LatoocarfianC|Dust2|Dust|DynKlank|Klank|Formant|EnvGen|BPF|PinkNoise|BrownNoise)\b"
)
_SYNTHDEF_RE = re.compile(r"\bSynthDef(?:\.new)?\s*\(\s*\\([A-Za-z_][A-Za-z0-9_]*)")
_VAR_DECL_RE = re.compile(r"\bvar\b")


def _strip_sc_comments_and_strings(source: str) -> str:
    """Replace comments and double-quoted string literals with whitespace preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            depth = 1
            while i < n and depth > 0:
                c2 = source[i]
                n2 = source[i + 1] if i + 1 < n else ""
                if c2 == "/" and n2 == "*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif c2 == "*" and n2 == "/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if c2 == "\n" else " ")
                    i += 1
        elif ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c2 = source[i]
                if c2 == "\\":
                    out.append("  ")
                    i += 2
                elif c2 == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if c2 == "\n" else " ")
                    i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _find_var_not_at_top_lines(cleaned: str) -> List[int]:
    """Detect `var` declarations placed after executable statements inside a block."""
    bad_lines: List[int] = []
    # Track per brace/paren block: [kind, seen_arg_header, seen_statement, line_num]
    stack: List[List[Any]] = []
    i = 0
    n = len(cleaned)
    line = 1
    token_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

    while i < n:
        ch = cleaned[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace() or ch == ";":
            i += 1
            continue
        if ch in ("{", "("):
            stack.append([ch, False, False])
            i += 1
            continue
        if ch in ("}", ")"):
            if stack:
                stack.pop()
            i += 1
            continue
        if ch == "|":
            # Skip |arg1=1, arg2=2| header only if block hasn't seen statements yet.
            end_pipe = cleaned.find("|", i + 1)
            if end_pipe != -1:
                line += cleaned[i : end_pipe + 1].count("\n")
                if stack and not stack[-1][2]:
                    stack[-1][1] = True
                i = end_pipe + 1
                continue
            i += 1
            continue

        m = token_re.match(cleaned, i)
        if m:
            word = m.group(0)
            if word == "arg":
                if stack and not stack[-1][2]:
                    # Skip until terminating semicolon of arg declaration.
                    semi = cleaned.find(";", m.end())
                    if semi != -1:
                        line += cleaned[m.end() : semi + 1].count("\n")
                        stack[-1][1] = True
                        i = semi + 1
                        continue
            elif word == "var":
                if stack and stack[-1][2]:
                    bad_lines.append(line)
                # Skip until terminating semicolon of var declaration.
                semi = cleaned.find(";", m.end())
                if semi != -1:
                    line += cleaned[m.end() : semi + 1].count("\n")
                    i = semi + 1
                    continue
                i = m.end()
                continue
            else:
                if stack:
                    stack[-1][2] = True
            i = m.end()
            continue

        if stack and ch not in (",",):
            stack[-1][2] = True
        i += 1

    return sorted(set(bad_lines))


def lint_sc_source(
    source: str,
    category: str = "sfx",
    strict_layers: bool = False,
) -> Dict[str, Any]:
    """Run static safety & StoneAge quality checks on SuperCollider source code."""
    cleaned = _strip_sc_comments_and_strings(source)
    errors: List[str] = []
    warnings: List[str] = []

    bad_var_lines = _find_var_not_at_top_lines(cleaned)
    if bad_var_lines:
        lines_str = ",".join(str(ln) for ln in bad_var_lines[:10])
        errors.append(f"var_not_at_top:lines={lines_str}")

    if category in _CATEGORIES_3D_DRY and _REVERB_UGENS.search(cleaned):
        found = sorted(set(_REVERB_UGENS.findall(cleaned)))
        errors.append(f"reverb_in_3d_oneshot:{','.join(found)}")

    synthdefs = _SYNTHDEF_RE.findall(cleaned)
    if strict_layers and len(synthdefs) < 3:
        errors.append(f"insufficient_layers:found={len(synthdefs)},min=3")

    if "LeakDC" not in cleaned:
        warnings.append("missing_leakdc")
    if "RandSeed" not in cleaned:
        warnings.append("missing_randseed")
    if _RAW_OSC_UGENS.search(cleaned) and not _ORGANIC_UGENS.search(cleaned):
        warnings.append("unmodulated_basic_osc")

    return {
        "ok": len(errors) == 0,
        "category": category,
        "synthdefs": synthdefs,
        "errors": errors,
        "warnings": warnings,
    }


def _get_sclang_version_tag() -> str:
    try:
        proc = subprocess.run(
            ["sclang", "-v"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return (proc.stdout + " " + proc.stderr).strip().splitlines()[0][:80]
    except Exception:
        return "unknown"


def _sc_quote(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def compile_sc_defs(
    scd_path: str,
    cache_dir: str | None = None,
    timeout: int = 60,
    force: bool = False,
) -> Dict[str, Any]:
    """Compile a .scd file returning SynthDef (or Array of SynthDefs) into cached .scsyndef files."""
    abs_scd = os.path.abspath(scd_path)
    if not os.path.isfile(abs_scd):
        raise FileNotFoundError(f"SC script not found: {abs_scd}")

    with open(abs_scd, "rb") as fh:
        src_bytes = fh.read()

    ver_tag = _get_sclang_version_tag()
    digest = hashlib.sha256(src_bytes + b"\0" + ver_tag.encode("utf-8")).hexdigest()[:20]
    root_cache = os.path.abspath(cache_dir or DEFAULT_CACHE_ROOT)
    entry_dir = os.path.join(root_cache, digest)
    manifest_path = os.path.join(entry_dir, "manifest.json")

    if not force and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                cached = json.load(fh)
            defs = cached.get("defs", {})
            if defs and all(os.path.isfile(info["scsyndef_path"]) for info in defs.values()):
                cached["cache_hit"] = True
                return cached
        except Exception:
            pass

    os.makedirs(entry_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stoneage_sc_compile_") as td:
        xdg_cfg = os.path.join(td, "xdg_cfg")
        os.makedirs(xdg_cfg, exist_ok=True)
        wrapper_path = os.path.join(td, "compile_wrapper.scd")
        tmp_manifest = os.path.join(entry_dir, "manifest.tmp.json")

        wrapper_code = (
            "(\n"
            "var targetPath, outDir, manifestPath, res, arr, fh, ok, errObj;\n"
            f'targetPath = "{_sc_quote(abs_scd)}";\n'
            f'outDir = "{_sc_quote(entry_dir)}";\n'
            f'manifestPath = "{_sc_quote(tmp_manifest)}";\n'
            "ok = false;\n"
            "try {\n"
            "    res = thisProcess.interpreter.executeFile(targetPath);\n"
            "    if(res.isNil) {\n"
            '        "ERROR: .scd returned nil; expected SynthDef or Array of SynthDefs".postln;\n'
            "        1.exit;\n"
            "    };\n"
            "    arr = if(res.isKindOf(SynthDef), { [res] }, { res.asArray });\n"
            "    arr = arr.select { |item| item.isKindOf(SynthDef) };\n"
            "    if(arr.isEmpty) {\n"
            '        "ERROR: .scd did not return any SynthDef instances".postln;\n'
            "        1.exit;\n"
            "    };\n"
            "    fh = File(manifestPath, \"w\");\n"
            '    fh.write("{\\n  \\"defs\\": {\\n");\n'
            "    arr.do { |d, idx|\n"
            "        var cns, nameStr, defFile;\n"
            "        nameStr = d.name.asString;\n"
            "        d.writeDefFile(outDir);\n"
            "        defFile = outDir +/+ (nameStr ++ \".scsyndef\");\n"
            "        cns = d.allControlNames.collect { |cn|\n"
            "            var dv;\n"
            "            dv = cn.defaultValue;\n"
            "            if(dv.isKindOf(Number), { dv = dv.asFloat }, { dv = 0.0 });\n"
            '            "      [\\"" ++ cn.name.asString ++ "\\", " ++ dv.asString ++ "]"\n'
            "        };\n"
            '        fh.write("    \\"" ++ nameStr ++ "\\": {\\n");\n'
            '        fh.write("      \\"name\\": \\"" ++ nameStr ++ "\\",\\n");\n'
            '        fh.write("      \\"scsyndef_path\\": \\"" ++ defFile.replace("\\\\", "\\\\\\\\").replace("\\"", "\\\\\\"") ++ "\\",\\n");\n'
            '        fh.write("      \\"controls\\": [\\n" ++ cns.join(",\\n") ++ "\\n      ]\\n");\n'
            '        fh.write("    }" ++ if(idx < (arr.size - 1), { "," }, { "" }) ++ "\\n");\n'
            "    };\n"
            '    fh.write("  }\\n}\\n");\n'
            "    fh.close;\n"
            "    ok = true;\n"
            "} { |err|\n"
            "    errObj = err;\n"
            '    ("ERROR: " ++ err.errorString).postln;\n'
            "};\n"
            "if(ok, { 0.exit }, { 1.exit });\n"
            ")\n"
        )
        with open(wrapper_path, "w", encoding="utf-8") as fh:
            fh.write(wrapper_code)

        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["XDG_CONFIG_HOME"] = xdg_cfg

        proc = subprocess.run(
            ["sclang", wrapper_path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    errors = [ln.strip() for ln in combined.splitlines() if SC_ERROR_PATTERN.search(ln)]
    if proc.returncode != 0 or not os.path.isfile(tmp_manifest):
        if os.path.exists(tmp_manifest):
            os.remove(tmp_manifest)
        raise RuntimeError(
            f"Failed to compile SynthDefs from '{abs_scd}' (rc={proc.returncode}): "
            + ("; ".join(errors) if errors else "\n".join(combined.splitlines()[-20:]))
        )

    with open(tmp_manifest, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    # Normalize controls list into dict for fast lookups while keeping list order.
    for info in manifest.get("defs", {}).values():
        ctrl_pairs = info.get("controls", [])
        info["control_defaults"] = {str(k): float(v) for k, v in ctrl_pairs}
    manifest["source_path"] = abs_scd
    manifest["sha256_prefix"] = digest
    manifest["sclang_version"] = ver_tag
    manifest["cache_hit"] = False

    with open(tmp_manifest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    os.replace(tmp_manifest, manifest_path)
    return manifest


def _pad4(data: bytes) -> bytes:
    rem = len(data) % 4
    if rem == 0:
        return data
    return data + (b"\x00" * (4 - rem))


def _osc_str(s: str) -> bytes:
    return _pad4(s.encode("utf-8") + b"\x00")


def _osc_blob(b: bytes) -> bytes:
    return struct.pack(">i", len(b)) + _pad4(b)


def _encode_osc_message(address: str, args: Sequence[Any]) -> bytes:
    tags = [","]
    payload: List[bytes] = []
    for arg in args:
        if isinstance(arg, bytes):
            tags.append("b")
            payload.append(_osc_blob(arg))
        elif isinstance(arg, bool):
            tags.append("i")
            payload.append(struct.pack(">i", 1 if arg else 0))
        elif isinstance(arg, int):
            tags.append("i")
            payload.append(struct.pack(">i", int(arg)))
        elif isinstance(arg, float):
            tags.append("f")
            payload.append(struct.pack(">f", float(arg)))
        elif isinstance(arg, str):
            tags.append("s")
            payload.append(_osc_str(arg))
        else:
            tags.append("f")
            payload.append(struct.pack(">f", float(arg)))
    return _osc_str(address) + _osc_str("".join(tags)) + b"".join(payload)


def _encode_osc_bundle(time_sec: float, messages: Sequence[bytes]) -> bytes:
    t = max(0.0, float(time_sec))
    secs = int(t)
    frac = int(round((t - secs) * (1 << 32)))
    if frac >= (1 << 32):
        secs += 1
        frac = 0
    parts = [b"#bundle\x00", struct.pack(">II", secs, frac)]
    for msg in messages:
        parts.append(struct.pack(">i", len(msg)))
        parts.append(msg)
    return b"".join(parts)


def write_nrt_score(score_path: str, packets: Sequence[bytes]) -> None:
    """Write a binary OSC NRT score file consumed by `scsynth -N`."""
    os.makedirs(os.path.dirname(os.path.abspath(score_path)), exist_ok=True)
    with open(score_path, "wb") as fh:
        for pkt in packets:
            fh.write(struct.pack(">i", len(pkt)))
            fh.write(pkt)


def _build_s_new_args(
    def_name: str,
    node_id: int,
    ctrl_defaults: Dict[str, float],
    user_args: Dict[str, Any] | None,
    duration_sec: float,
    seed: int,
    out_bus: int = 0,
) -> List[Any]:
    osc_args: List[Any] = [def_name, int(node_id), 0, 0]
    merged: Dict[str, Any] = {}
    if "out" in ctrl_defaults:
        merged["out"] = int(out_bus)
    if "dur" in ctrl_defaults:
        merged["dur"] = float(duration_sec)
    if "seed" in ctrl_defaults:
        merged["seed"] = float(seed)
    if user_args:
        for k, v in user_args.items():
            if not ctrl_defaults or k in ctrl_defaults:
                merged[str(k)] = v
    for k, v in merged.items():
        osc_args.append(k)
        osc_args.append(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
    return osc_args


def render_sc_synthdef(
    compiled_def: Dict[str, Any],
    out_wav: str,
    duration_sec: float,
    sr: int = 44100,
    channels: int = 1,
    args: Dict[str, Any] | None = None,
    events: Sequence[Dict[str, Any]] | None = None,
    seed: int = 1001,
    timeout: int = 60,
) -> Dict[str, Any]:
    """Render one compiled .scsyndef via `scsynth -N` using a pure-Python binary OSC score."""
    abs_out = os.path.abspath(out_wav)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    if os.path.exists(abs_out):
        os.remove(abs_out)

    def_name = str(compiled_def["name"])
    def_path = str(compiled_def["scsyndef_path"])
    ctrl_defaults = compiled_def.get("control_defaults") or {
        str(k): float(v) for k, v in compiled_def.get("controls", [])
    }

    with open(def_path, "rb") as fh:
        def_bytes = fh.read()

    dur = max(0.05, float(duration_sec))
    init_msgs: List[bytes] = [_encode_osc_message("/d_recv", [def_bytes])]
    event_bundles: List[Tuple[float, List[bytes]]] = []

    if events:
        for idx, ev in enumerate(events):
            ev_t = max(0.0, min(dur - 0.001, float(ev.get("time", 0.0))))
            ev_args = dict(args or {})
            if isinstance(ev.get("args"), dict):
                ev_args.update(ev["args"])
            ev_seed = int(ev.get("seed", seed + idx * 31))
            snew_args = _build_s_new_args(def_name, 1000 + idx, ctrl_defaults, ev_args, dur, ev_seed)
            msg = _encode_osc_message("/s_new", snew_args)
            if ev_t <= 1e-6:
                init_msgs.append(msg)
            else:
                event_bundles.append((ev_t, [msg]))
    else:
        snew_args = _build_s_new_args(def_name, 1000, ctrl_defaults, args, dur, seed)
        init_msgs.append(_encode_osc_message("/s_new", snew_args))

    event_bundles.sort(key=lambda item: item[0])
    packets: List[bytes] = [_encode_osc_bundle(0.0, init_msgs)]
    for ev_t, msgs in event_bundles:
        packets.append(_encode_osc_bundle(ev_t, msgs))
    packets.append(_encode_osc_bundle(dur, [_encode_osc_message("/c_set", [0, 0])]))

    with tempfile.TemporaryDirectory(prefix="stoneage_scnrt_") as td:
        score_path = os.path.join(td, "score.osc")
        write_nrt_score(score_path, packets)
        cmd = [
            "scsynth",
            "-N",
            score_path,
            "_",
            abs_out,
            str(int(sr)),
            "WAV",
            "float",
            "-o",
            str(int(channels)),
            "-i",
            "0",
            "-D",
            "0",
            "-R",
            "0",
            "-V",
            "-1",
        ]
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    ok = proc.returncode == 0 and os.path.isfile(abs_out) and os.path.getsize(abs_out) > 44
    return {
        "ok": ok,
        "returncode": proc.returncode,
        "out_wav": abs_out,
        "error": "" if ok else (combined or f"scsynth failed rc={proc.returncode}"),
    }


def _batch_worker(task: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    compiled_def, job = task
    return render_sc_synthdef(
        compiled_def,
        out_wav=job["out_wav"],
        duration_sec=float(job["duration_sec"]),
        sr=int(job.get("sr", 44100)),
        channels=int(job.get("channels", 1)),
        args=job.get("args"),
        events=job.get("events"),
        seed=int(job.get("seed", 1001)),
        timeout=int(job.get("timeout", 60)),
    )


def render_sc_batch(
    compiled_def: Dict[str, Any],
    jobs: Sequence[Dict[str, Any]],
    max_workers: int | None = None,
) -> List[Dict[str, Any]]:
    """Render many parameter variations of one compiled SynthDef in parallel via scsynth -N."""
    if not jobs:
        return []
    workers = max(1, min(int(max_workers or min(8, os.cpu_count() or 4)), len(jobs)))
    if workers == 1 or len(jobs) == 1:
        return [_batch_worker((compiled_def, job)) for job in jobs]
    tasks = [(compiled_def, dict(job)) for job in jobs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_batch_worker, tasks))


def run_legacy_sclang_nrt(
    scd_path: str,
    out_wav: str,
    params: Dict[str, Any] | str | None = None,
    timeout: int = 120,
    extra_env: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Run a standalone STONEAGE_SC_OUT_WAV headless `sclang` NRT script."""
    abs_scd = os.path.abspath(scd_path)
    abs_out = os.path.abspath(out_wav)
    if not os.path.isfile(abs_scd):
        return {
            "ok": False,
            "returncode": -1,
            "out_wav": abs_out,
            "errors": [f"SC script is not a regular file: {abs_scd}"],
            "log_tail": "",
        }

    out_dir = os.path.dirname(abs_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(abs_out):
        os.remove(abs_out)

    with tempfile.TemporaryDirectory(prefix="stoneage_sc_") as td:
        xdg_cfg = os.path.join(td, "xdg_cfg")
        os.makedirs(xdg_cfg, exist_ok=True)

        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["XDG_CONFIG_HOME"] = xdg_cfg
        env["STONEAGE_SC_OUT_WAV"] = abs_out

        if isinstance(params, dict):
            params_path = os.path.join(td, "params.json")
            with open(params_path, "w", encoding="utf-8") as fh:
                json.dump(params, fh, indent=2)
            env["STONEAGE_SC_PARAMS_JSON"] = params_path
        elif isinstance(params, str) and params:
            abs_params = os.path.abspath(params)
            if not os.path.isfile(abs_params):
                return {
                    "ok": False,
                    "returncode": -1,
                    "out_wav": abs_out,
                    "errors": [f"Params JSON file not found: {abs_params}"],
                    "log_tail": "",
                }
            env["STONEAGE_SC_PARAMS_JSON"] = abs_params

        if extra_env:
            env.update(extra_env)

        try:
            proc = subprocess.run(
                ["sclang", abs_scd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            combined = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
            return {
                "ok": False,
                "returncode": -2,
                "out_wav": abs_out,
                "errors": [f"sclang timed out after {timeout}s (check top-of-block var declarations and 0.exit)"],
                "log_tail": "\n".join(combined.splitlines()[-30:]),
            }
        except FileNotFoundError:
            return {
                "ok": False,
                "returncode": -3,
                "out_wav": abs_out,
                "errors": ["sclang executable not found on PATH"],
                "log_tail": "",
            }

    combined_log = (proc.stdout + "\n" + proc.stderr).strip()
    sc_errors = [ln.strip() for ln in combined_log.splitlines() if SC_ERROR_PATTERN.search(ln)]
    if proc.returncode != 0:
        sc_errors.append(f"sclang exited with status {proc.returncode}")
    if not os.path.isfile(abs_out) or os.path.getsize(abs_out) <= 44:
        sc_errors.append(f"Output WAV missing or empty: {abs_out}")

    return {
        "ok": len(sc_errors) == 0,
        "returncode": proc.returncode,
        "out_wav": abs_out,
        "errors": sc_errors,
        "log_tail": "\n".join(combined_log.splitlines()[-30:]),
    }
