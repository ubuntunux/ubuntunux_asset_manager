#!/usr/bin/env python3
"""Outliner-style compilable Haskell Super Header (`spec_headers/*.hs`) tool.

Subcommands:
  check          Validate intent clarity (no ambiguous undefined/error TODO/empty leaf,
                 no deferred type errors) and syntax/type `ghc --make -fno-code`
                 compilation (no .hi/.o leaks).
  build          Compile & link spec_headers/*.hs into a native binary via `ghc --make`
                 (no .hi/.o leaks unless --out is specified).
  run            Evaluate Outline.specExamples or a 1-line pure Haskell expression
                 with [EVAL] / [LEAF] output.
  outline        Display full hierarchical spec ([EXPANDED]/[LEAF: "..."]) trees
                 and actual source call stacks without summarization.
  summary        Display compact hierarchical directory/module overview (`fns:` summary).
  diff           Parse git diff + untracked spec_headers/*.hs into structured Intent Delta
                 (TYPE_*, FN_DRILLED_DOWN, FN_COLLAPSED, FN_MODIFIED, affected @target).
  check-anchors  Check `-- @anchor: <path> :: sym1, sym2` drift against source files.
  resolve        Zoom-preserving Code -> Spec drift sync (prune orphans, sync @anchor,
                 add new modules, refresh Outline.hs & OUTLINE_VERBOSE.txt).
  extract        Bootstrap SpecPrelude.hs, <= 190 LOC <Module>Spec.hs, and Outline.hs
                 directly from Rust (.rs) or Haskell (.hs) sources even when empty
                 (--verbose also writes OUTLINE_VERBOSE.txt with full call stacks).
  --self-test    Run synthetic end-to-end self-tests in a temporary directory.

All CLI subcommand output (stdout + stderr) is automatically teed to
`tmp/<YYYYMMDD_HHMMSS>_spec_tool_<tag>.log` (disable with `--no-log`).
"""

from __future__ import annotations

import argparse
import configparser
from dataclasses import asdict, dataclass, field
import difflib
import fnmatch
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_ROOT = pathlib.Path.cwd()
DEFAULT_SPEC_DIR = "spec_headers"
CONFIG_FILENAME = "spec_headers.ini"
MAX_SPEC_LOC = 200
PRELUDE_NAME = "SpecPrelude.hs"
ENTRY_MODULE_NAME = "Outline"
ENTRY_FN_NAME = "main"
NON_OUTLINE_FNS = {"specExamples"}


@dataclass
class SpecConfig:
    spec_dir: str = DEFAULT_SPEC_DIR
    roots: List[str] = field(default_factory=lambda: ["crates/*/src", "packages/*/src", "src"])
    extensions: List[str] = field(default_factory=lambda: [".rs", ".hs"])
    strip_dirs: List[str] = field(default_factory=lambda: ["crates", "packages", "src"])
    exclude: List[str] = field(default_factory=list)
    max_loc: int = 0


def _split_csv(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


PRELUDE_CONFIG_RE = re.compile(
    r"\bspecProjectConfig\s*=\s*SpecProjectConfig\s*\{(.*?)\}",
    re.DOTALL,
)
PRELUDE_LIST_FIELD_RE = {
    "roots": re.compile(r"\broots\s*=\s*\[(.*?)\]", re.DOTALL),
    "extensions": re.compile(r"\bextensions\s*=\s*\[(.*?)\]", re.DOTALL),
    "strip_dirs": re.compile(r"\bstripDirs\s*=\s*\[(.*?)\]", re.DOTALL),
    "exclude": re.compile(r"\bexclude\s*=\s*\[(.*?)\]", re.DOTALL),
}
PRELUDE_MAX_LOC_RE = re.compile(r"\bmaxLoc\s*=\s*(\d+)\b")


def _apply_prelude_spec_config(prelude_path: pathlib.Path, cfg: SpecConfig) -> None:
    if not prelude_path.is_file():
        return
    raw = prelude_path.read_text(encoding="utf-8")
    code = strip_hs_comments_and_strings(raw, strip_strings=False)
    m = PRELUDE_CONFIG_RE.search(code)
    if not m:
        return
    body = m.group(1)
    for attr, pat in PRELUDE_LIST_FIELD_RE.items():
        fm = pat.search(body)
        if not fm:
            continue
        items = [s.strip() for s in STRING_RE.findall(fm.group(1)) if s.strip()]
        if attr == "extensions":
            items = [e if e.startswith(".") else f".{e}" for e in items]
        setattr(cfg, attr, items)
    mm = PRELUDE_MAX_LOC_RE.search(body)
    if mm:
        cfg.max_loc = max(0, int(mm.group(1)))


def load_spec_config(root: pathlib.Path, spec_dir_override: Optional[str] = None) -> SpecConfig:
    cfg = SpecConfig()
    ini_path = root / CONFIG_FILENAME
    parser: Optional[configparser.ConfigParser] = None
    if ini_path.is_file():
        parser = configparser.ConfigParser()
        parser.read(ini_path, encoding="utf-8")
        if parser.has_section("spec"):
            ini_spec_dir = parser["spec"].get("spec_dir", "").strip()
            if ini_spec_dir:
                cfg.spec_dir = ini_spec_dir
    if spec_dir_override:
        cfg.spec_dir = spec_dir_override
    # Precedence: built-in defaults -> SpecPrelude.hs `specProjectConfig` -> optional legacy spec_headers.ini -> --spec-dir.
    _apply_prelude_spec_config(root / cfg.spec_dir / PRELUDE_NAME, cfg)
    if parser is not None and parser.has_section("spec"):
        sec = parser["spec"]
        if "spec_dir" in sec and sec["spec_dir"].strip():
            cfg.spec_dir = sec["spec_dir"].strip()
        if "roots" in sec:
            cfg.roots = _split_csv(sec["roots"])
        if "extensions" in sec:
            cfg.extensions = [
                e if e.startswith(".") else f".{e}" for e in _split_csv(sec["extensions"])
            ]
        if "strip_dirs" in sec:
            cfg.strip_dirs = _split_csv(sec["strip_dirs"])
        if "exclude" in sec:
            cfg.exclude = _split_csv(sec["exclude"])
        if "max_loc" in sec and sec["max_loc"].strip():
            cfg.max_loc = max(0, int(sec["max_loc"].strip()))
    if spec_dir_override:
        cfg.spec_dir = spec_dir_override
    return cfg

GHC_FLAGS = [
    "--make",
    "-fno-code",
    "-Wno-ambiguous-fields",
    "-XGHC2021",
    "-XOverloadedRecordDot",
    "-XDuplicateRecordFields",
    "-XNoFieldSelectors",
]
GHC_BUILD_FLAGS = [f for f in GHC_FLAGS if f != "-fno-code"]

BARE_UNDEFINED_RE = re.compile(r"\bundefined\b(?!\s*::)")
ERROR_TODO_RE = re.compile(
    r'\berror\s+"(?:TODO|FIXME|unimplemented|not implemented|stub)\b',
    re.IGNORECASE,
)
EMPTY_LEAF_RE = re.compile(r'\bleaf(?:On)?\b[^"\n]*?"\s*"')
OPTIONS_GHC_RE = re.compile(r"\{-#\s*OPTIONS_GHC\b(.*?)#-\}", re.DOTALL | re.IGNORECASE)

META_DOMAIN_RE = re.compile(r"^--\s*@spec-domain:\s*(.+?)\s*$")
META_TARGET_RE = re.compile(r"^--\s*@target:\s*(.+?)\s*$")
META_ANCHOR_RE = re.compile(r"^--\s*@anchor:\s*(.+?)\s*::\s*(.+?)\s*$")

DELIV_TARGET_RE = re.compile(r'\bTargetFile\s+"((?:\\.|[^"\\])*)"')
DELIV_ASSET_RE = re.compile(r'\bAssetFile\s+"((?:\\.|[^"\\])*)"')
DELIV_EXPORT_RE = re.compile(r'\bMustExport\s*\[(.*?)\]', re.DOTALL)
DELIV_SCHEMA_RE = re.compile(r'\bJsonSchema\s+"((?:\\.|[^"\\])*)"')
DECLARATIVE_MARKER_RE = re.compile(
    r"\b(?:Declarative|SpecDerivation|mkSpec|mkDomainSpec|mkAppSpec|mkCliSpec)\b"
)
AUTO_INVENTORY_MARKER_RE = re.compile(r"\bAutoInventory\b")

MODULE_RE = re.compile(r"^module\s+([A-Z][A-Za-z0-9_.]*)")
TYPE_START_RE = re.compile(r"^(data|newtype|type)\s+([A-Z][A-Za-z0-9_']*)")
TOP_SIG_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\s*::(.*)$")
TOP_DEF_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\b")
IDENT_RE = re.compile(r"\b[a-z_][A-Za-z0-9_']*\b")
STRING_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
DOT_FIELD_RE = re.compile(r"(?<=[A-Za-z0-9_)\]])\.([a-z_][A-Za-z0-9_']*)")

LEAF_BODY_RE = re.compile(
    r'^\s*leaf(?:On)?\b(?:\s+.*?)?\s+"((?:\\.|[^"\\])*)"\s*$',
    re.DOTALL,
)
INLINE_LEAF_RE = re.compile(r'\bleaf(?:On)?\b[^"\n]*?"((?:\\.|[^"\\])*)"')

HS_KEYWORDS = {
    "case",
    "class",
    "data",
    "default",
    "deriving",
    "do",
    "else",
    "forall",
    "if",
    "import",
    "in",
    "infix",
    "infixl",
    "infixr",
    "instance",
    "let",
    "module",
    "newtype",
    "of",
    "then",
    "type",
    "where",
    "otherwise",
    "not",
    "map",
    "filter",
    "foldl",
    "foldr",
    "maybe",
    "either",
    "Just",
    "Nothing",
    "True",
    "False",
    "leaf",
    "leafOn",
    "intent",
    "invariant",
}


@dataclass
class AnchorSpec:
    path: str
    symbols: List[str]


@dataclass
class DeclSpec:
    name: str
    kind: str  # "type" or "fn"
    signature: str = ""
    raw_text: str = ""
    status: str = "EXPANDED"  # "LEAF" or "EXPANDED" (for fn)
    leaf_intent: str = ""
    inline_leaves: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)


@dataclass
class SpecModule:
    rel_path: str
    module_name: str
    domain: str
    loc: int
    targets: List[str]
    anchors: List[AnchorSpec]
    types: Dict[str, DeclSpec]
    functions: Dict[str, DeclSpec]
    decl_order: List[Tuple[str, str]]  # (kind, name)
    imports: List[str]
    sync_mode: str = "auto"  # "declarative" or "auto"
    derivation_exports: List[str] = field(default_factory=list)
    derivation_assets: List[str] = field(default_factory=list)


def strip_hs_comments_and_strings(text: str, strip_strings: bool = True) -> str:
    """Strip Haskell line/nested-block comments (blanking pragmas) and optional literals."""
    out: List[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if c == "{" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif c == "-" and nxt == "}":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if c == "{" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if c == "-" and nxt == "-":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if strip_strings and c == '"':
            out.append(" ")
            i += 1
            while i < n:
                sc = text[i]
                if sc == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if sc == '"':
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if sc == "\n" else " ")
                i += 1
            continue
        if strip_strings and c == "'":
            if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                out.append("   ")
                i += 3
                continue
            if i + 3 < n and text[i + 1] == "\\" and text[i + 3] == "'":
                out.append("    ")
                i += 4
                continue
        out.append(c)
        i += 1
    return "".join(out)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _strip_record_dot_fields(code: str) -> str:
    return DOT_FIELD_RE.sub("", code)


def _split_top_level_blocks(text: str) -> List[List[str]]:
    """Group non-empty lines into top-level Haskell declaration blocks."""
    lines = text.splitlines()
    blocks: List[List[str]] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("--") or stripped.startswith("{-"):
            i += 1
            continue
        if line[0].isspace():
            i += 1
            continue
        block = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s:
                # Look ahead: stop if next non-blank line begins at column 0.
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j >= n or not lines[j][0].isspace():
                    break
                block.append(nxt)
                i += 1
                continue
            if nxt[0].isspace():
                block.append(nxt)
                i += 1
            else:
                break
        blocks.append(block)
    return blocks


def _extract_rhs_and_guards(def_text: str) -> str:
    """Return all expression text inside guard clauses (`| g = ...`) and RHS (`= ...`),
    skipping the function name and parameter patterns before the first top-level `|` or `=`."""
    cleaned = strip_hs_comments_and_strings(def_text, strip_strings=True)
    paren = 0
    brace = 0
    bracket = 0
    # Find the earliest top-level `|` (guard) or `=` (direct definition) excluding `==`, `/=`, `<=`, `>=`, `=>`, `||`.
    for i, ch in enumerate(cleaned):
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif paren == 0 and brace == 0 and bracket == 0:
            prev_c = cleaned[i - 1] if i > 0 else " "
            next_c = cleaned[i + 1] if i + 1 < len(cleaned) else " "
            if ch == "|" and prev_c != "|" and next_c != "|":
                return def_text[i + 1 :].strip()
            if ch == "=" and prev_c not in "=!<>/:" and next_c not in "=>":
                return def_text[i + 1 :].strip()
    return ""


def _extract_rhs(def_text: str) -> str:
    """Return RHS expression after top-level `=` (ignoring `==`, `/=`, `<=`, `>=`, `=>`)."""
    cleaned = strip_hs_comments_and_strings(def_text, strip_strings=True)
    paren = 0
    brace = 0
    bracket = 0
    for i, ch in enumerate(cleaned):
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "=" and paren == 0 and brace == 0 and bracket == 0:
            prev_c = cleaned[i - 1] if i > 0 else " "
            next_c = cleaned[i + 1] if i + 1 < len(cleaned) else " "
            if prev_c in "=!<>/:" or next_c in "=>":
                continue
            return def_text[i + 1 :].strip()
    return ""


def _parse_single_fn_body(fn_name: str, sig: str, def_blocks: List[List[str]]) -> DeclSpec:
    raw_parts = ([sig] if sig else []) + ["\n".join(b) for b in def_blocks]
    raw_text = "\n".join(raw_parts).strip()

    status = "EXPANDED"
    leaf_intent = ""
    if len(def_blocks) == 1:
        block_text = "\n".join(def_blocks[0])
        if "|" not in strip_hs_comments_and_strings(block_text.split("=", 1)[0] if "=" in block_text else ""):
            rhs = _extract_rhs(block_text)
            m = LEAF_BODY_RE.match(rhs)
            if m:
                status = "LEAF"
                leaf_intent = m.group(1)

    inline_leaves: List[str] = []
    if status == "EXPANDED":
        for b in def_blocks:
            no_comments = strip_hs_comments_and_strings("\n".join(b), strip_strings=False)
            for lm in INLINE_LEAF_RE.finditer(no_comments):
                inline_leaves.append(lm.group(1))

    return DeclSpec(
        name=fn_name,
        kind="fn",
        signature=sig.strip(),
        raw_text=raw_text,
        status=status,
        leaf_intent=leaf_intent,
        inline_leaves=inline_leaves,
        calls=[],
    )


def parse_spec_text(rel_path: str, text: str) -> SpecModule:
    lines = text.splitlines()
    domain = ""
    targets: List[str] = []
    anchors: List[AnchorSpec] = []
    module_name = pathlib.Path(rel_path).stem
    imports: List[str] = []

    for line in lines:
        dm = META_DOMAIN_RE.match(line)
        if dm:
            domain = dm.group(1).strip()
            continue
        tm = META_TARGET_RE.match(line)
        if tm:
            targets.append(tm.group(1).strip())
            continue
        am = META_ANCHOR_RE.match(line)
        if am:
            syms = [s.strip() for s in am.group(2).split(",") if s.strip()]
            anchors.append(AnchorSpec(path=am.group(1).strip(), symbols=syms))
            continue
        mm = MODULE_RE.match(line)
        if mm:
            module_name = mm.group(1)
            continue
        im = re.match(r"^import\s+(?:qualified\s+)?([A-Z][A-Za-z0-9_.]*)", line)
        if im:
            imports.append(im.group(1))

    blocks = _split_top_level_blocks(text)
    types: Dict[str, DeclSpec] = {}
    fn_sigs: Dict[str, str] = {}
    fn_defs: Dict[str, List[List[str]]] = {}
    decl_order: List[Tuple[str, str]] = []
    seen_order: Set[Tuple[str, str]] = set()

    for block in blocks:
        head = block[0]
        if head.startswith(("module ", "import ", "infix", "instance ", "class ", "where")):
            continue
        tm = TYPE_START_RE.match(head)
        if tm:
            tname = tm.group(2)
            raw = "\n".join(block).strip()
            types[tname] = DeclSpec(name=tname, kind="type", signature=head.strip(), raw_text=raw, status="TYPE")
            key = ("type", tname)
            if key not in seen_order:
                decl_order.append(key)
                seen_order.add(key)
            continue
        sm = TOP_SIG_RE.match(head)
        if sm:
            fname = sm.group(1)
            fn_sigs[fname] = "\n".join(block).strip()
            key = ("fn", fname)
            if key not in seen_order:
                decl_order.append(key)
                seen_order.add(key)
            continue
        dm = TOP_DEF_RE.match(head)
        if dm:
            fname = dm.group(1)
            if fname in HS_KEYWORDS:
                continue
            fn_defs.setdefault(fname, []).append(block)
            key = ("fn", fname)
            if key not in seen_order:
                decl_order.append(key)
                seen_order.add(key)

    functions: Dict[str, DeclSpec] = {}
    for kind, name in decl_order:
        if kind != "fn":
            continue
        sig = fn_sigs.get(name, "")
        defs = fn_defs.get(name, [])
        if not sig and not defs:
            continue
        functions[name] = _parse_single_fn_body(name, sig, defs)

    code_with_strings = strip_hs_comments_and_strings(text, strip_strings=False)
    code_no_strings = strip_hs_comments_and_strings(text, strip_strings=True)
    derivation_exports: List[str] = []
    derivation_assets: List[str] = []
    if module_name == "SpecPrelude":
        sync_mode = "declarative"
    else:
        for tm in DELIV_TARGET_RE.finditer(code_with_strings):
            tpath = tm.group(1).strip()
            if tpath and tpath not in targets:
                targets.append(tpath)
        for am in DELIV_ASSET_RE.finditer(code_with_strings):
            apath = am.group(1).strip()
            if apath and apath not in derivation_assets:
                derivation_assets.append(apath)
        for em in DELIV_EXPORT_RE.finditer(code_with_strings):
            for sym in STRING_RE.findall(em.group(1)):
                s = sym.strip()
                if s and s not in derivation_exports:
                    derivation_exports.append(s)
        for sm in DELIV_SCHEMA_RE.finditer(code_with_strings):
            s = sm.group(1).strip()
            if s and s not in derivation_exports:
                derivation_exports.append(s)
        if AUTO_INVENTORY_MARKER_RE.search(code_no_strings):
            sync_mode = "auto"
        elif DECLARATIVE_MARKER_RE.search(code_no_strings):
            sync_mode = "declarative"
        else:
            sync_mode = "auto"

    return SpecModule(
        rel_path=rel_path.replace("\\", "/"),
        module_name=module_name,
        domain=domain,
        loc=len(lines),
        targets=targets,
        anchors=anchors,
        types=types,
        functions=functions,
        decl_order=decl_order,
        imports=imports,
        sync_mode=sync_mode,
        derivation_exports=derivation_exports,
        derivation_assets=derivation_assets,
    )


def populate_call_graph(modules: Sequence[SpecModule]) -> None:
    """Resolve intra-module and cross-module spec calls in appearance order."""
    by_name: Dict[str, SpecModule] = {m.module_name: m for m in modules}
    for mod in modules:
        known: Set[str] = set(mod.functions.keys())
        for imp in mod.imports:
            if imp in by_name and imp != "SpecPrelude":
                known.update(by_name[imp].functions.keys())
        for fn in mod.functions.values():
            if fn.status == "LEAF":
                fn.calls = []
                continue
            def_only = fn.raw_text
            if fn.signature and def_only.startswith(fn.signature):
                def_only = def_only[len(fn.signature) :]
            code = _strip_record_dot_fields(strip_hs_comments_and_strings(def_only, strip_strings=True))
            # Skip LHS parameter names while preserving guard expressions and RHS bodies.
            rhs_parts = []
            for blk in _split_top_level_blocks(code):
                rhs = _extract_rhs_and_guards("\n".join(blk))
                rhs_parts.append(rhs if rhs else "\n".join(blk))
            scan = " ".join(rhs_parts)
            calls: List[str] = []
            seen: Set[str] = set()
            for tok in IDENT_RE.findall(scan):
                if tok == fn.name or tok in HS_KEYWORDS or tok not in known:
                    continue
                if tok not in seen:
                    calls.append(tok)
                    seen.add(tok)
            fn.calls = calls


def load_spec_modules(root: pathlib.Path, spec_dir: pathlib.Path) -> List[SpecModule]:
    files = sorted(spec_dir.rglob("*.hs"))
    mods = [
        parse_spec_text(str(fp.relative_to(root)), fp.read_text(encoding="utf-8"))
        for fp in files
    ]
    populate_call_graph(mods)
    return mods


def audit_spec_file(root: pathlib.Path, fp: pathlib.Path, max_loc: int = 0) -> List[str]:
    _ = max_loc
    rel = str(fp.relative_to(root)).replace("\\", "/")
    text = fp.read_text(encoding="utf-8")
    hits: List[str] = []
    is_prelude = fp.name == PRELUDE_NAME

    for m in OPTIONS_GHC_RE.finditer(text):
        ln = _line_of(text, m.start())
        for tok in m.group(1).split():
            if tok in ("-fdefer-type-errors", "-fdefer-typed-holes"):
                hits.append(f"{rel}:{ln}: forbidden OPTIONS_GHC `{tok}`")

    no_comments = strip_hs_comments_and_strings(text, strip_strings=False)
    code_only = strip_hs_comments_and_strings(text, strip_strings=True)

    if not is_prelude:
        for idx, line in enumerate(code_only.splitlines(), start=1):
            if BARE_UNDEFINED_RE.search(line):
                hits.append(
                    f"{rel}:{idx}: bare `undefined` is ambiguous; use `leaf`/`leafOn` with a concrete intent description"
                )
        for idx, line in enumerate(no_comments.splitlines(), start=1):
            if ERROR_TODO_RE.search(line):
                hits.append(
                    f"{rel}:{idx}: use `leaf`/`leafOn` with a concrete intent description instead of `error \"TODO...\"`"
                )
            if EMPTY_LEAF_RE.search(line):
                hits.append(
                    f"{rel}:{idx}: empty leaf/leafOn description is ambiguous; describe the intent"
                )

    mod = parse_spec_text(rel, text)
    if not is_prelude:
        if mod.module_name == ENTRY_MODULE_NAME and ENTRY_FN_NAME not in mod.functions:
            hits.append(
                f"{rel}:1: `{ENTRY_MODULE_NAME}` must declare a `{ENTRY_FN_NAME}` entry function"
            )

    return hits


def run_ghc_check(root: pathlib.Path, spec_dir: pathlib.Path, files: Sequence[pathlib.Path]) -> List[str]:
    ghc = shutil.which("ghc")
    if not ghc:
        return ["ghc binary not found in PATH"]
    if not files:
        return [f"no .hs files found in {spec_dir}"]
    hits: List[str] = []
    with tempfile.TemporaryDirectory(prefix="ubx_spec_ghc_") as tmpdir:
        cmd = [
            ghc,
            *GHC_FLAGS,
            f"-i{spec_dir}",
            f"-hidir={tmpdir}",
            f"-odir={tmpdir}",
            *[str(fp) for fp in files],
        ]
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            hits.append(f"ghc -fno-code failed (exit={proc.returncode}):\n{detail}")
    leaked = sorted(
        str(p.relative_to(root))
        for ext in ("*.hi", "*.o")
        for p in spec_dir.rglob(ext)
    )
    if leaked:
        hits.append(f"compiler artifacts leaked into {spec_dir.name}/: {leaked}")
    return hits


def _find_leaked_artifacts(root: pathlib.Path, spec_dir: pathlib.Path) -> List[str]:
    return sorted(
        str(p.relative_to(root))
        for ext in ("*.hi", "*.o")
        for p in spec_dir.rglob(ext)
    )


def _hs_str(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _compile_and_link_runner(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    main_src: str,
    out_bin: Optional[pathlib.Path] = None,
) -> Tuple[bool, float, int, str]:
    ghc = shutil.which("ghc")
    if not ghc:
        return False, 0.0, 0, "ghc binary not found in PATH"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ubx_spec_build_") as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        main_path = tmp_path / "SpecRunnerMain.hs"
        main_path.write_text(main_src, encoding="utf-8")
        bin_path = out_bin.resolve() if out_bin is not None else (tmp_path / "spec_runner")
        if out_bin is not None:
            bin_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ghc,
            *GHC_BUILD_FLAGS,
            f"-i{spec_dir}",
            f"-hidir={tmpdir}",
            f"-odir={tmpdir}",
            "-main-is",
            "SpecRunnerMain.specRunnerMain",
            "-o",
            str(bin_path),
            str(main_path),
        ]
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, check=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detail = (proc.stderr or proc.stdout).strip()
        leaked = _find_leaked_artifacts(root, spec_dir)
        if proc.returncode != 0:
            msg = f"ghc --make failed (exit={proc.returncode}):\n{detail}"
            if leaked:
                msg += f"\ncompiler artifacts leaked into {spec_dir.name}/: {leaked}"
            return False, elapsed_ms, 0, msg
        bin_size = bin_path.stat().st_size if bin_path.is_file() else 0
        if leaked:
            return False, elapsed_ms, bin_size, f"compiler artifacts leaked into {spec_dir.name}/: {leaked}"
        return True, elapsed_ms, bin_size, detail


def _audit_all_specs(
    root: pathlib.Path, spec_dir: pathlib.Path, max_loc: int = 0
) -> Tuple[List[pathlib.Path], List[str]]:
    if not spec_dir.is_dir():
        return [], [f"missing directory: {spec_dir}"]
    files = sorted(spec_dir.rglob("*.hs"))
    if not files:
        return [], [f"no .hs files found in {spec_dir}"]
    hits: List[str] = []
    for fp in files:
        hits.extend(audit_spec_file(root, fp, max_loc=max_loc))
    return files, hits


EXTRACT_MAX_LOC = 190
EXTRACT_PRELUDE_SRC = """{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE GHC2021 #-}
{-# LANGUAGE MonoLocalBinds #-}
{-# LANGUAGE NoFieldSelectors #-}
{-# LANGUAGE OverloadedRecordDot #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE UndecidableInstances #-}

-- | Core eDSL and single source of truth (SSoT) for outliner-style Haskell
-- Super Headers (`spec_headers/*.hs`). Uses zero external dependencies (`base` only).
--
-- == Design Model (Unidirectional: Spec -> Realized Code)
-- Specs declare intent (`What`), deliverables (`TargetFile`, `MustExport`,
-- `JsonSchema`, `AssetFile`, ...), rules, and executable assertions. Production
-- source files never need reverse pointers (`@spec`) back to `spec_headers/`.
--
-- == Rules Enforced by GHC vs `spec_tool.py`
-- 1. `ghc-undefined-trap`: Importing `SpecPrelude` blocks bare `undefined` at
--    compile time (custom `TypeError` under `NoImplicitPrelude`, ambiguity error
--    under implicit `Prelude`). `spec_tool check` also guards files without it.
-- 2. `static-pragma-and-stub-guard`: `spec_tool check` rejects
--    `-fdefer-type-errors`, `-fdefer-typed-holes`, `error "TODO..."`, and
--    unexecuted empty `leaf ""`.
-- 3. `nix-unidirectional-mapping`: Default mapping follows `specProjectConfig`
--    in `SpecPrelude.hs` (optional legacy fallback: `spec_headers.ini`);
--    explicit/multi-file mappings use `TargetFile` in `SpecDerivation`.
-- 4. `resolve-sync-boundary`: `Declarative` specs (`mkSpec`/`Declarative`) are
--    authoritative (`Spec <= Realized`) and never pruned or mutated by
--    `spec_tool resolve`. Only `AutoInventory` functions (`fn :: String -> String`
--    with `leafOn ctx "<sym>: ..."`) are auto-synced by `resolve`.
-- 5. `entry-point-and-standalone-run`: `Outline.hs` declares `main :: IO ()`
--    invoking `verifySpecs`, runnable standalone via
--    `ghc -e Outline.main -ispec_headers spec_headers/Outline.hs` or `spec_tool run`.
module SpecPrelude
  ( module BasePrelude
  , undefined
  , SpecLeaf (..)
  , SpecViolation (..)
  , leaf
  , leafOn
  , intent
  , invariant
  , requires
  , ensures
  , (|>)
  , SyncMode (..)
  , Deliverable (..)
  , Rule (..)
  , SpecAssert (..)
  , SpecDerivation (..)
  , mkSpec
  , withSyncMode
  , withOutputs
  , withRules
  , withAssertions
  , produces
  , evalExample
  , verifySpecs
  , SpecProjectConfig (..)
  , specProjectConfig
  , ToolRule (..)
  , specToolContract
  )
where

import Prelude as BasePrelude hiding (undefined)
import Prelude qualified as RawPrelude
import Control.Exception (Exception (..), SomeException, evaluate, fromException, throw, try)
import Data.Char (isAlphaNum, isSpace)
import Data.List (isInfixOf)
import GHC.TypeLits (ErrorMessage (..), TypeError)
import System.Exit (exitFailure)
import System.IO (IOMode (ReadMode), hFileSize, hGetContents', hSetEncoding, utf8, withBinaryFile, withFile)

-- ---------------------------------------------------------------------------
-- 1. Outliner & Live Assertion eDSL
-- ---------------------------------------------------------------------------

class NoUndefined where
instance
  TypeError ('Text "Bare `undefined` is disallowed in specs; use `leaf` or `leafOn` with a concrete intent.") =>
  NoUndefined

undefined :: NoUndefined => a
undefined = RawPrelude.undefined

-- | Typed exception for intentionally folded outline nodes.
newtype SpecLeaf = SpecLeaf String
  deriving (Eq)

instance Show SpecLeaf where
  show (SpecLeaf msg) = "SPEC_LEAF: " <> msg

instance Exception SpecLeaf

-- | Typed exception for violated spec contracts (empty leaf, pre/postcondition).
newtype SpecViolation = SpecViolation String
  deriving (Eq)

instance Show SpecViolation where
  show (SpecViolation msg) = "SPEC_VIOLATION: " <> msg

instance Exception SpecViolation

-- | Collapsed outline node without explicit dependency capture.
{-# NOINLINE leaf #-}
leaf :: String -> a
leaf msg
  | all isSpace msg = throw (SpecViolation "Empty leaf intent description")
  | otherwise = throw (SpecLeaf msg)

-- | Collapsed outline node that consumes `deps` so `-Wall` emits zero unused-match
-- warnings while keeping the node folded for implementation.
{-# NOINLINE leafOn #-}
leafOn :: deps -> String -> a
leafOn !_deps msg
  | all isSpace msg = throw (SpecViolation "Empty leaf intent description")
  | otherwise = throw (SpecLeaf msg)

-- | Lightweight semantic annotation wrapper (zero runtime cost in specs).
intent :: String -> a -> a
intent _ x = x

-- | Lightweight invariant annotation wrapper (zero runtime cost in specs).
invariant :: String -> a -> a
invariant _ x = x

-- | Live precondition guard executed when the spec value is evaluated.
requires :: Bool -> String -> a -> a
requires cond msg x
  | cond = x
  | otherwise = throw (SpecViolation ("PRECONDITION: " <> msg))

-- | Live postcondition guard executed when the spec value is evaluated.
ensures :: (a -> Bool) -> String -> a -> a
ensures ok msg x
  | ok x = x
  | otherwise = throw (SpecViolation ("POSTCONDITION: " <> msg))

-- | Left-to-right pipeline operator for top-down outliner readability.
infixl 1 |>
(|>) :: a -> (a -> b) -> b
x |> f = f x

-- ---------------------------------------------------------------------------
-- 2. Unidirectional Spec Derivation eDSL
-- ---------------------------------------------------------------------------

-- | Synchronization authority between spec modules and source files.
data SyncMode
  = Declarative
  | AutoInventory
  deriving (Eq, Show)

-- | Realized output expected to exist in the target repository.
data Deliverable
  = TargetFile FilePath
  | MustExport [String]
  | JsonSchema String
  | CliCommand String
  | AssetFile FilePath
  | CustomOutput String String
  deriving (Eq, Show)

-- | Architecture or domain contract rule attached to a derivation.
data Rule
  = Invariant String
  | StateRule String
  | Forbidden String
  deriving (Eq, Show)

-- | Executable boolean assertion checked during `verifySpecs`.
data SpecAssert = Assert String Bool
  deriving (Eq, Show)

-- | Self-contained declarative spec bundle describing outputs, rules, and checks.
data SpecDerivation = SpecDerivation
  { specName :: String
  , syncMode :: SyncMode
  , outputs :: [Deliverable]
  , rules :: [Rule]
  , assertions :: [SpecAssert]
  }
  deriving (Eq, Show)

-- | Create a new `Declarative` derivation with empty lists.
mkSpec :: String -> SpecDerivation
mkSpec name =
  SpecDerivation
    { specName = name
    , syncMode = Declarative
    , outputs = []
    , rules = []
    , assertions = []
    }

withSyncMode :: SyncMode -> SpecDerivation -> SpecDerivation
withSyncMode mode d = d {syncMode = mode}

withOutputs :: [Deliverable] -> SpecDerivation -> SpecDerivation
withOutputs xs d = d {outputs = d.outputs <> xs}

withRules :: [Rule] -> SpecDerivation -> SpecDerivation
withRules xs d = d {rules = d.rules <> xs}

withAssertions :: [SpecAssert] -> SpecDerivation -> SpecDerivation
withAssertions xs d = d {assertions = d.assertions <> xs}

-- | Inline deliverable tagging combinator (zero runtime cost in specs).
produces :: Deliverable -> a -> a
produces _ x = x

-- ---------------------------------------------------------------------------
-- 3. Native Standalone Verifier (`ghc -e Outline.main`)
-- ---------------------------------------------------------------------------

readUtf8File :: FilePath -> IO (Either IOError String)
readUtf8File path =
  try @IOError $
    withFile path ReadMode $ \\h -> do
      hSetEncoding h utf8
      hGetContents' h

checkFileExists :: FilePath -> IO Bool
checkFileExists path = do
  res <- try @IOError (withBinaryFile path ReadMode hFileSize)
  pure (either (const False) (const True) res)

isIdentChar :: Char -> Bool
isIdentChar c = isAlphaNum c || c == '_'

hasWord :: String -> String -> Bool
hasWord needle haystack
  | null needle = False
  | otherwise = go True haystack
  where
    go _ [] = False
    go atStart rest@(c : cs)
      | atStart && startsWithWord needle rest = True
      | otherwise = go (not (isIdentChar c)) cs

    startsWithWord [] [] = True
    startsWithWord [] (h : _) = not (isIdentChar h)
    startsWithWord (n : ns) (h : hs) = n == h && startsWithWord ns hs
    startsWithWord _ [] = False

firstLineOf :: SomeException -> String
firstLineOf ex =
  case lines (displayException ex) of
    (l : _) -> l
    [] -> displayException ex

-- | Evaluate a single `(label, value)` example, separating `[LEAF]` from `[ERROR]`.
evalExample :: String -> String -> IO String
evalExample label raw = do
  res <- try @SomeException (evaluate (foldr seq () raw) >> pure raw)
  case res of
    Right val -> do
      putStrLn ("[EVAL] " <> label <> " => " <> val)
      pure "EVAL"
    Left ex ->
      case fromException @SpecLeaf ex of
        Just leafEx -> do
          putStrLn ("[LEAF] " <> label <> " => " <> show leafEx)
          pure "LEAF"
        Nothing -> do
          putStrLn ("[ERROR] " <> label <> " => " <> firstLineOf ex)
          pure "ERROR"

checkAssert :: String -> SpecAssert -> IO String
checkAssert sname (Assert label cond) = do
  res <- try @SomeException (evaluate cond)
  case res of
    Right True -> do
      putStrLn ("[ASSERT-PASS] " <> sname <> " :: " <> label)
      pure "PASS"
    Right False -> do
      putStrLn ("[ASSERT-FAIL] " <> sname <> " :: " <> label)
      pure "FAIL"
    Left ex ->
      case fromException @SpecLeaf ex of
        Just leafEx -> do
          putStrLn ("[ASSERT-LEAF] " <> sname <> " :: " <> label <> " => " <> show leafEx)
          pure "LEAF"
        Nothing -> do
          putStrLn ("[ASSERT-FAIL] " <> sname <> " :: " <> label <> " => " <> firstLineOf ex)
          pure "FAIL"

checkDeliverables :: SpecDerivation -> IO (Int, Int)
checkDeliverables d = do
  let targetPaths = [p | TargetFile p <- d.outputs]
      assetPaths = [p | AssetFile p <- d.outputs]
      mustExports = concat [syms | MustExport syms <- d.outputs]
      schemas = [ty | JsonSchema ty <- d.outputs]
      cliCmds = [cmd | CliCommand cmd <- d.outputs]
      customs = [(k, v) | CustomOutput k v <- d.outputs]
  loaded <- mapM (\\p -> fmap (p,) (readUtf8File p)) targetPaths
  tRes <- mapM reportTarget loaded
  let contents = [body | (_, Right body) <- loaded]
  aRes <- mapM reportAsset assetPaths
  eRes <- mapM (reportExport contents) mustExports
  sRes <- mapM (reportSchema contents) schemas
  cRes <- mapM (reportCli contents) cliCmds
  mapM_ reportCustom customs
  let allRes = tRes <> aRes <> eRes <> sRes <> cRes
      okCnt = length (filter id allRes)
      failCnt = length (filter not allRes)
  pure (okCnt, failCnt)
  where
    prefix = d.specName <> " :: "
    reportTarget (p, Right _) = do
      putStrLn ("[REALIZED] " <> prefix <> "TargetFile " <> p)
      pure True
    reportTarget (p, Left _) = do
      putStrLn ("[UNREALIZED] " <> prefix <> "TargetFile " <> p <> " (missing)")
      pure False
    reportAsset p = do
      exists <- checkFileExists p
      if exists
        then putStrLn ("[REALIZED] " <> prefix <> "AssetFile " <> p) >> pure True
        else putStrLn ("[UNREALIZED] " <> prefix <> "AssetFile " <> p <> " (missing)") >> pure False
    reportExport contents sym
      | any (hasWord sym) contents = do
          putStrLn ("[REALIZED] " <> prefix <> "MustExport " <> sym)
          pure True
      | otherwise = do
          putStrLn ("[UNREALIZED] " <> prefix <> "MustExport " <> sym <> " (not found in TargetFile(s))")
          pure False
    reportSchema contents ty
      | any (\\body -> hasWord ty body && hasWord "JsonSchema" body) contents = do
          putStrLn ("[REALIZED] " <> prefix <> "JsonSchema " <> ty)
          pure True
      | otherwise = do
          putStrLn ("[UNREALIZED] " <> prefix <> "JsonSchema " <> ty <> " (type + JsonSchema not found)")
          pure False
    reportCli contents cmd
      | any (cmd `isInfixOf`) contents = do
          putStrLn ("[REALIZED] " <> prefix <> "CliCommand " <> cmd)
          pure True
      | otherwise = do
          putStrLn ("[UNREALIZED] " <> prefix <> "CliCommand " <> cmd <> " (not found in TargetFile(s))")
          pure False
    reportCustom (k, v) =
      putStrLn ("[CUSTOM] " <> prefix <> k <> ": " <> v)

-- | Verify all assertions, realized deliverables, and example evaluations.
verifySpecs :: [SpecDerivation] -> [(String, String)] -> IO ()
verifySpecs derivations examples = do
  assertTags <- concat <$> mapM (\\d -> mapM (checkAssert d.specName) d.assertions) derivations
  delivCounts <- mapM checkDeliverables derivations
  exTags <- mapM (uncurry evalExample) examples
  let assertPass = length (filter (== "PASS") assertTags)
      assertFail = length (filter (== "FAIL") assertTags)
      realizedCnt = sum (map fst delivCounts)
      unrealizedCnt = sum (map snd delivCounts)
      evalCnt = length (filter (== "EVAL") exTags)
      leafCnt = length (filter (== "LEAF") exTags)
      errCnt = length (filter (== "ERROR") exTags)
      totalErrs = assertFail + unrealizedCnt + errCnt
      summary =
        "asserts=" <> show assertPass <> "/" <> show (assertPass + assertFail)
          <> " realized=" <> show realizedCnt
          <> " unrealized=" <> show unrealizedCnt
          <> " evaluated=" <> show evalCnt
          <> " leaves=" <> show leafCnt
          <> " errors=" <> show errCnt
  if totalErrs > 0
    then do
      putStrLn ("[spec-verify:FAIL] " <> summary)
      exitFailure
    else putStrLn ("[spec-verify:PASS] " <> summary)

-- ---------------------------------------------------------------------------
-- 4. Project Scan Config & Explicit Boundary Contract for `spec_tool.py`
-- ---------------------------------------------------------------------------

-- | GHC-checked project scan settings (replaces legacy `spec_headers.ini`).
data SpecProjectConfig = SpecProjectConfig
  { roots :: [String]
  , extensions :: [String]
  , stripDirs :: [String]
  , exclude :: [String]
  , maxLoc :: Int
  }
  deriving (Eq, Show)

specProjectConfig :: SpecProjectConfig
specProjectConfig =
  SpecProjectConfig
    { roots = ["crates/*/src", "packages/*/src", "src"]
    , extensions = [".rs", ".hs"]
    , stripDirs = ["crates", "packages", "src"]
    , exclude = []
    , maxLoc = 0
    }

-- | Machine-readable contract describing rules enforced by GHC vs `spec_tool.py`.
data ToolRule = ToolRule
  { ruleId :: String
  , enforcedBy :: String
  , summary :: String
  }
  deriving (Eq, Show)

specToolContract :: [ToolRule]
specToolContract =
  [ ToolRule
      "ghc-undefined-trap"
      "GHC (+ spec_tool check)"
      "Importing SpecPrelude blocks bare undefined at compile time; spec_tool check also guards modules without SpecPrelude."
  , ToolRule
      "static-pragma-and-stub-guard"
      "spec_tool check"
      "Rejects -fdefer-type-errors, -fdefer-typed-holes, error \\"TODO...\\", and unexecuted empty leaf \\"\\"."
  , ToolRule
      "nix-unidirectional-mapping"
      "SpecDerivation / specProjectConfig"
      "Default mapping follows specProjectConfig in SpecPrelude.hs (optional legacy fallback: spec_headers.ini); explicit or multi-file mappings use TargetFile. Production source code must never carry @spec reverse pointers."
  , ToolRule
      "resolve-sync-boundary"
      "spec_tool resolve"
      "Declarative specs (mkSpec/Declarative) are authoritative (Spec <= Realized) and never pruned or mutated by resolve. Only AutoInventory fn :: String -> String leafOn stubs are auto-synced."
  , ToolRule
      "entry-point-and-standalone-run"
      "Outline.main"
      "Outline.hs declares main :: IO () invoking verifySpecs, runnable standalone via `ghc -e Outline.main -ispec_headers spec_headers/Outline.hs` or `spec_tool run`."
  ]
"""

EXTRACT_HS_RESERVED = {
    "as", "case", "class", "data", "default", "deriving", "do", "else", "family",
    "forall", "hiding", "if", "import", "in", "infix", "infixl", "infixr",
    "instance", "let", "mdo", "module", "newtype", "of", "pattern", "proc",
    "qualified", "rec", "role", "then", "type", "where",
}

EXTRACT_HS_PRELUDE = EXTRACT_HS_RESERVED | {
    "abs", "acos", "acosh", "all", "and", "any", "appendFile", "asin", "asinh",
    "atan", "atan2", "atanh", "break", "ceiling", "compare", "concat", "concatMap",
    "const", "cos", "cosh", "curry", "cycle", "div", "divMod", "drop", "dropWhile",
    "either", "elem", "ensures", "enumFrom", "enumFromThen", "enumFromThenTo", "enumFromTo",
    "error", "evalExample", "even", "exp", "fail", "filter", "flip", "floor", "fmap", "foldl",
    "foldl1", "foldr", "foldr1", "fromEnum", "fromInteger", "fromIntegral",
    "fromRational", "fst", "gcd", "getChar", "getLine", "head", "id", "init",
    "intent", "interact", "invariant", "ioError", "iterate", "last", "lcm", "leaf",
    "leafOn", "length", "lines", "log", "logBase", "lookup", "main", "map", "mapM",
    "mapM_", "max", "maxBound", "maximum", "maybe", "min", "minBound", "minimum",
    "mkSpec", "mod", "negate", "not", "notElem", "null", "odd", "or", "otherwise", "pi",
    "pred", "print", "produces", "product", "properFraction", "pure", "putStr", "putStrLn",
    "quot", "quotRem", "read", "readFile", "realToFrac", "recip", "rem", "repeat",
    "replicate", "requires", "return", "reverse", "round", "scanl", "scanl1", "scanr", "scanr1",
    "seq", "sequence", "sequence_", "show", "signum", "sin", "sinh", "snd", "span",
    "specProjectConfig", "specToolContract", "splitAt", "sqrt", "subtract", "succ", "sum", "tail", "take", "takeWhile",
    "tan", "tanh", "toEnum", "truncate", "uncurry", "undefined", "unlines", "unzip",
    "unzip3", "unwords", "userError", "verifySpecs", "withAssertions", "withOutputs",
    "withRules", "withSyncMode", "words", "writeFile", "zip", "zip3", "zipWith",
    "zipWith3",
}

_EXT_RS_TEST_RE = re.compile(r"^\s*#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_EXT_RS_ATTR_RE = re.compile(r"^\s*#\[")
_EXT_RS_ENUM_RE = re.compile(r"^pub(?:\([^)]*\))?\s+enum\s+([A-Z][A-Za-z0-9_]*)\b")
_EXT_RS_STRUCT_RE = re.compile(r"^pub(?:\([^)]*\))?\s+struct\s+([A-Z][A-Za-z0-9_]*)\b")
_EXT_RS_FN_RE = re.compile(r"^\s*pub(?:\([^)]*\))?\s+(?:async\s+|const\s+|unsafe\s+)?fn\s+([a-z_][A-Za-z0-9_]*)\b")
_EXT_RS_IMPL_RE = re.compile(r"^impl\b")
_EXT_HS_TYPE_RE = re.compile(r"^(data|newtype)\s+([A-Z][A-Za-z0-9_']*)\b")
_EXT_HS_SIG_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\s*::(.*)$")
_EXT_IO_RE = re.compile(r"\bIO\b")


@dataclass
class _ExtType:
    name: str
    kind: str  # "enum" | "record" | "opaque"
    variants: List[str] = field(default_factory=list)
    fields: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class _ExtFn:
    src_name: str
    hs_name: str
    summary: str


@dataclass
class _ExtModule:
    rel_path: str
    spec_domain: str
    hs_module: str
    entry_fn: str
    types: List[_ExtType]
    fns: List[_ExtFn]
    anchors: List[str]


def _ext_hs_str(text: str) -> str:
    clean = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")
    return f'"{clean[:110]}"'


def _ext_brace_delta(line: str) -> int:
    no_c = line.split("//", 1)[0]
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_c)
    return cleaned.count("{") - cleaned.count("}")


def _ext_camel(name: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", name) if p]
    return "item" if not parts else parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def _ext_pascal(name: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", name) if p]
    return "Item" if not parts else "".join(p[:1].upper() + p[1:] for p in parts)


def _ext_snake(name: str) -> str:
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"[^a-z0-9_]", "_", s1.lower())


def _ext_safe_field(raw: str, camel: bool) -> str:
    cand = _ext_camel(raw) if camel else raw
    if not cand or not cand[0].islower() or cand in EXTRACT_HS_RESERVED:
        return f"f_{cand or 'val'}"
    return cand


def _ext_map_rs_type(raw: str, local_types: Set[str]) -> str:
    t = raw.strip().lstrip("&")
    t = re.sub(r"^'[a-z_][A-Za-z0-9_]*\s+", "", t)
    t = re.sub(r"^mut\s+", "", t).strip()
    if t in ("f32", "f64"):
        return "Float"
    if t in ("i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"):
        return "Int"
    if t == "bool":
        return "Bool"
    if t in ("String", "str"):
        return "String"
    m_opt = re.match(r"^Option<(.+)>$", t)
    if m_opt:
        inner = _ext_map_rs_type(m_opt.group(1), local_types)
        return f"Maybe {inner}" if " " not in inner else f"Maybe ({inner})"
    m_vec = re.match(r"^Vec<(.+)>$", t)
    if m_vec:
        return f"[{_ext_map_rs_type(m_vec.group(1), local_types)}]"
    m_arr = re.match(r"^\[([^;]+);\s*\d+\]$", t)
    if m_arr:
        return f"[{_ext_map_rs_type(m_arr.group(1), local_types)}]"
    return t if t in local_types else "String"


def _ext_map_hs_type(raw: str, local_types: Set[str]) -> str:
    t = raw.strip().lstrip("!")
    while t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    if t in ("Int", "Int8", "Int16", "Int32", "Int64", "Integer", "Word", "Word8", "Word16", "Word32", "Word64"):
        return "Int"
    if t in ("Float", "Double"):
        return "Float"
    if t == "Bool":
        return "Bool"
    if t in ("Text", "String", "ByteString", "Char"):
        return "String"
    m_maybe = re.match(r"^Maybe\s+(.+)$", t)
    if m_maybe:
        inner = _ext_map_hs_type(m_maybe.group(1), local_types)
        return f"Maybe {inner}" if " " not in inner else f"Maybe ({inner})"
    m_list = re.match(r"^\[(.+)\]$", t)
    if m_list:
        return f"[{_ext_map_hs_type(m_list.group(1), local_types)}]"
    return t if t in local_types else "String"


def _ext_strip_rs_tests(lines: Sequence[str]) -> List[str]:
    out: List[str] = []
    i, n = 0, len(lines)
    while i < n:
        if _EXT_RS_TEST_RE.match(lines[i]):
            i += 1
            while i < n and (_EXT_RS_ATTR_RE.match(lines[i]) or not lines[i].strip()):
                i += 1
            depth, seen = 0, False
            while i < n:
                no_c = lines[i].split("//", 1)[0]
                if "{" in no_c:
                    seen = True
                depth += _ext_brace_delta(lines[i])
                i += 1
                if (seen and depth <= 0) or (not seen and ";" in no_c):
                    break
            continue
        out.append(lines[i])
        i += 1
    return out


def _ext_collect_rs_braces(lines: Sequence[str], start: int) -> Tuple[List[str], int]:
    body: List[str] = []
    i, n, depth, seen = start, len(lines), 0, False
    while i < n:
        no_c = lines[i].split("//", 1)[0]
        if "{" in no_c:
            seen = True
        body.append(no_c)
        depth += _ext_brace_delta(lines[i])
        i += 1
        if (seen and depth <= 0) or (not seen and ";" in no_c):
            break
    return body, i


def _module_to_rel_path(hs_module: str) -> pathlib.Path:
    return pathlib.Path(*hs_module.split(".")).with_suffix(".hs")


def _step_fn_name(hs_module: str) -> str:
    return f"step{hs_module.split('.')[-1]}"


def _ext_con_id(segment: str) -> str:
    if re.match(r"^[A-Z][A-Za-z0-9_]*$", segment):
        return segment
    out = _ext_pascal(segment)
    if not out or not out[0].isupper():
        return f"M{out}"
    return out


def _ext_unique_module(base: str, used: Set[str]) -> str:
    cand, idx = base, 2
    parts = base.split(".")
    prefix_parts, leaf = parts[:-1], parts[-1]
    while cand in used:
        new_leaf = f"{leaf}{idx}"
        cand = ".".join([*prefix_parts, new_leaf]) if prefix_parts else new_leaf
        idx += 1
    used.add(cand)
    return cand


def _ext_safe_fn_name(cand: str, used: Set[str]) -> str:
    base = cand if cand and (cand[0].islower() or cand[0] == "_") else f"fn_{cand or 'item'}"
    if base in EXTRACT_HS_PRELUDE:
        base = f"{base}'"
    name = base
    idx = 2
    while name in used:
        name = f"{base}{idx}"
        idx += 1
    used.add(name)
    return name


def _ext_hierarchical_module(
    rel_path: str,
    used_mods: Set[str],
    strip_dirs: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    posix = rel_path.replace("\\", "/")
    parts = list(pathlib.PurePosixPath(posix).parts)
    strip_set = set(strip_dirs) if strip_dirs is not None else {"crates", "packages", "src"}
    dir_parts = [p for p in parts[:-1] if p and p != "." and p not in strip_set]
    stem = pathlib.PurePosixPath(posix).stem
    mod_segments = [_ext_con_id(seg) for seg in dir_parts] + [_ext_con_id(stem)]
    base_mod = ".".join(mod_segments)
    hs_module = _ext_unique_module(base_mod, used_mods)
    domain_segments = [re.sub(r"[^a-z0-9_]", "_", p.lower()) for p in dir_parts] + [
        re.sub(r"[^a-z0-9_]", "_", stem.lower())
    ]
    spec_domain = "/".join(seg for seg in domain_segments if seg)
    return hs_module, spec_domain


def _prune_empty_parent_dirs(path: pathlib.Path, stop_at: pathlib.Path) -> None:
    stop_res = stop_at.resolve()
    cur = path.parent.resolve()
    while cur != stop_res:
        try:
            cur.relative_to(stop_res)
        except ValueError:
            break
        if cur.is_dir() and not any(cur.iterdir()):
            cur.rmdir()
            cur = cur.parent
        else:
            break


def _ext_parse_rs(
    root: pathlib.Path,
    fp: pathlib.Path,
    used_mods: Set[str],
    strip_dirs: Optional[Sequence[str]] = None,
) -> _ExtModule:
    rel = fp.relative_to(root).as_posix()
    raw_text = fp.read_text(encoding="utf-8", errors="ignore")
    lines = _ext_strip_rs_tests(raw_text.splitlines())
    hs_module, spec_domain = _ext_hierarchical_module(rel, used_mods, strip_dirs=strip_dirs)
    types: List[_ExtType] = []
    raw_fns: List[Tuple[str, str]] = []
    seen_types: Set[str] = set()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        m_en = _EXT_RS_ENUM_RE.match(line)
        if m_en:
            name = m_en.group(1)
            body, i = _ext_collect_rs_braces(lines, i)
            if name not in seen_types:
                seen_types.add(name)
                joined = "\n".join(body)
                inner = joined[joined.find("{") + 1 : joined.rfind("}")] if "{" in joined and "}" in joined else ""
                variants: List[str] = []
                opaque = False
                for part in inner.split(","):
                    p = re.sub(r"#\[[^\]]*\]", "", part).strip()
                    if not p:
                        continue
                    mv = re.match(r"^([A-Z][A-Za-z0-9_]*)$", p)
                    if mv:
                        variants.append(mv.group(1))
                    else:
                        opaque = True
                        break
                types.append(
                    _ExtType(name=name, kind="enum", variants=variants[:12])
                    if variants and not opaque
                    else _ExtType(name=name, kind="opaque")
                )
            continue
        m_st = _EXT_RS_STRUCT_RE.match(line)
        if m_st:
            name = m_st.group(1)
            body, i = _ext_collect_rs_braces(lines, i)
            if name not in seen_types:
                seen_types.add(name)
                joined = "\n".join(body)
                fields: List[Tuple[str, str]] = []
                if "{" in joined and "}" in joined:
                    for part in joined[joined.find("{") + 1 : joined.rfind("}")].split(","):
                        p = re.sub(r"#\[[^\]]*\]", "", part).strip()
                        mf = re.match(r"^(?:pub(?:\([^)]*\))?\s+)?([a-z_][A-Za-z0-9_]*)\s*:\s*(.+)$", p, re.DOTALL)
                        if mf:
                            fields.append((_ext_safe_field(mf.group(1), camel=True), mf.group(2).strip()))
                types.append(_ExtType(name=name, kind="record" if fields else "opaque", fields=fields[:12]))
            continue
        if _EXT_RS_IMPL_RE.match(line):
            depth, seen = 0, False
            while i < n:
                no_c = lines[i].split("//", 1)[0]
                if depth == 1:
                    mf = _EXT_RS_FN_RE.match(no_c)
                    if mf:
                        raw_fns.append((mf.group(1), no_c.split("{", 1)[0].strip()))
                if "{" in no_c:
                    seen = True
                depth += _ext_brace_delta(lines[i])
                i += 1
                if seen and depth <= 0:
                    break
            continue
        mf = _EXT_RS_FN_RE.match(line)
        if mf and not line[0].isspace():
            raw_fns.append((mf.group(1), line.split("//", 1)[0].split("{", 1)[0].strip()))
        i += 1
    entry_fn = _step_fn_name(hs_module)
    fns: List[_ExtFn] = []
    seen_hs_fns: Set[str] = set()
    for src_name, sig in raw_fns:
        hs_name = _ext_safe_fn_name(_ext_camel(src_name), seen_hs_fns)
        fns.append(_ExtFn(src_name=src_name, hs_name=hs_name, summary=f"{src_name}: {sig or src_name}"))
    anchors = [s for s in [t.name for t in types] + [f.src_name for f in fns] if re.search(rf"\b{re.escape(s)}\b", raw_text)]
    anchors = list(dict.fromkeys(anchors))[:12]
    return _ExtModule(rel, spec_domain, hs_module, entry_fn, types, fns, anchors)


def _ext_parse_hs(
    root: pathlib.Path,
    fp: pathlib.Path,
    used_mods: Set[str],
    strip_dirs: Optional[Sequence[str]] = None,
) -> _ExtModule:
    rel = fp.relative_to(root).as_posix()
    raw_text = fp.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.split("--", 1)[0].rstrip() for ln in raw_text.splitlines() if not ln.lstrip().startswith("#")]
    hs_module, spec_domain = _ext_hierarchical_module(rel, used_mods, strip_dirs=strip_dirs)
    types: List[_ExtType] = []
    raw_fns: List[Tuple[str, str]] = []
    seen_types: Set[str] = set()
    i, n = 0, len(lines)

    def _collect_hs_blk(start: int) -> Tuple[List[str], int]:
        blk, j = [lines[start]], start + 1
        while j < n:
            nxt = lines[j]
            if not nxt.strip():
                k = j + 1
                while k < n and not lines[k].strip():
                    k += 1
                if k >= n or not lines[k][0].isspace():
                    break
                blk.append(nxt)
                j += 1
            elif nxt[0].isspace():
                blk.append(nxt)
                j += 1
            else:
                break
        return blk, j

    while i < n:
        line = lines[i]
        if not line.strip() or line[0].isspace():
            i += 1
            continue
        m_td = _EXT_HS_TYPE_RE.match(line)
        if m_td:
            tname = m_td.group(2)
            blk, i = _collect_hs_blk(i)
            if tname in seen_types:
                continue
            seen_types.add(tname)
            joined = re.sub(r"\bderiving\b.*$", "", " ".join(s.strip() for s in blk)).strip()
            if "=" not in joined or ("{" in joined and "}" not in joined):
                types.append(_ExtType(name=tname, kind="opaque"))
                continue
            rhs = joined.split("=", 1)[1].strip()
            if "{" in rhs and "}" in rhs and "|" not in rhs.split("{", 1)[0]:
                fields: List[Tuple[str, str]] = []
                for part in rhs[rhs.find("{") + 1 : rhs.rfind("}")].split(","):
                    mf = re.match(r"^([a-z_][A-Za-z0-9_']*)\s*::\s*(.+)$", part.strip())
                    if mf:
                        fields.append((_ext_safe_field(mf.group(1), camel=False), mf.group(2).strip()))
                types.append(_ExtType(name=tname, kind="record" if fields else "opaque", fields=fields[:12]))
                continue
            parts = [p.strip() for p in rhs.split("|")]
            if parts and all(re.match(r"^[A-Z][A-Za-z0-9_']*$", p) for p in parts):
                types.append(_ExtType(name=tname, kind="enum", variants=parts[:12]))
            else:
                types.append(_ExtType(name=tname, kind="opaque"))
            continue
        m_fn = _EXT_HS_SIG_RE.match(line)
        if m_fn:
            fname = m_fn.group(1)
            blk, i = _collect_hs_blk(i)
            sig = " ".join(s.strip() for s in blk)
            if not _EXT_IO_RE.search(sig) and "forall " not in sig and fname != "main":
                raw_fns.append((fname, sig))
            continue
        i += 1
    entry_fn = _step_fn_name(hs_module)
    fns: List[_ExtFn] = []
    seen_hs_fns: Set[str] = set()
    for src_name, sig in raw_fns:
        hs_name = _ext_safe_fn_name(src_name, seen_hs_fns)
        fns.append(_ExtFn(src_name=src_name, hs_name=hs_name, summary=sig))
    anchors = [s for s in [t.name for t in types] + [f.src_name for f in fns] if re.search(rf"\b{re.escape(s)}\b", raw_text)]
    anchors = list(dict.fromkeys(anchors))[:12]
    return _ExtModule(rel, spec_domain, hs_module, entry_fn, types, fns, anchors)


def _ext_render_module(mod: _ExtModule, is_rust: bool, max_loc: int = 0) -> str:
    local_names = {t.name for t in mod.types}
    map_ty = _ext_map_rs_type if is_rust else _ext_map_hs_type
    used_ctors: Set[str] = set()
    type_blocks: List[List[str]] = []
    for t in mod.types:
        if t.kind == "enum" and t.variants:
            clean_vars = [v for v in t.variants if v not in used_ctors and not used_ctors.add(v)]
            if clean_vars:
                type_blocks.append([f"data {t.name} = {' | '.join(clean_vars)} deriving (Eq, Ord, Show)"])
                continue
        if t.kind == "record" and t.fields:
            ctor = t.name if t.name not in used_ctors else f"Mk{t.name}"
            used_ctors.add(ctor)
            blk = [f"data {t.name} = {ctor}"]
            for idx, (fname, ftype) in enumerate(t.fields):
                blk.append(f"  {'{' if idx == 0 else ','} {fname} :: {map_ty(ftype, local_names)}")
            blk.extend(["  }", "  deriving (Eq, Show)"])
            type_blocks.append(blk)
            continue
        ctor = t.name if t.name not in used_ctors else f"Mk{t.name}"
        used_ctors.add(ctor)
        type_blocks.append([f"data {t.name} = {ctor} String deriving (Eq, Show)"])

    header = [
        "{-# LANGUAGE DuplicateRecordFields #-}",
        "{-# LANGUAGE GHC2021 #-}",
        "{-# LANGUAGE NoFieldSelectors #-}",
        "{-# LANGUAGE OverloadedRecordDot #-}",
    ]

    def _assemble(t_blks: List[List[str]], fn_list: List[_ExtFn], truncated_cnt: int) -> str:
        exp_items = [f"{b[0].split()[1]} (..)" for b in t_blks] + [f.hs_name for f in fn_list]
        out = list(header) + [""]
        if exp_items:
            out.extend([
                f"module {mod.hs_module}",
                "  ( " + "\n  , ".join(exp_items),
                "  )",
                "where",
            ])
        else:
            out.append(f"module {mod.hs_module} () where")
        out.append("")
        if fn_list:
            out.extend(["import SpecPrelude (leafOn)", ""])
        for blk in t_blks:
            out.extend(blk + [""])
        for f in fn_list:
            out.extend([f"{f.hs_name} :: String -> String", f"{f.hs_name} ctx = leafOn ctx {_ext_hs_str(f.summary)}", ""])
        if truncated_cnt > 0:
            out.append(f"-- Note: truncated {truncated_cnt} decl(s) to fit max_loc={max_loc}")
        return "\n".join(out).rstrip() + "\n"

    chosen_t, chosen_f = list(type_blocks), list(mod.fns)
    if max_loc <= 0:
        return _assemble(chosen_t, chosen_f, 0)
    truncated = 0
    budget = max(1, min(max_loc, EXTRACT_MAX_LOC if max_loc >= MAX_SPEC_LOC else max_loc))
    while True:
        src = _assemble(chosen_t, chosen_f, truncated)
        if len(src.splitlines()) <= budget:
            return src
        if chosen_f:
            chosen_f.pop()
            truncated += 1
        elif chosen_t:
            chosen_t.pop()
            truncated += 1
        else:
            return src


def _ext_render_outline(mods: Sequence[_ExtModule], default_target: str = "") -> str:
    _ = (mods, default_target)
    lines = [
        "{-# LANGUAGE DuplicateRecordFields #-}",
        "{-# LANGUAGE GHC2021 #-}",
        "{-# LANGUAGE NoFieldSelectors #-}",
        "{-# LANGUAGE OverloadedRecordDot #-}",
        "",
        "module Outline",
        "  ( OutlineState (..)",
        "  , main",
        "  , specExamples",
        "  )",
        "where",
        "",
        "import SpecPrelude (leafOn)",
        "",
        "data OutlineState = OutlineState",
        "  { activeStage :: String",
        "  }",
        "  deriving (Eq, Show)",
        "",
        "main :: OutlineState -> OutlineState",
        'main st = leafOn st "Top-level architecture outline"',
        "",
        "specExamples :: [(String, String)]",
        "specExamples =",
        '  [ ("outline:init", (OutlineState "ready").activeStage)',
        '  , ("entry:main(leaf)", (main (OutlineState "init")).activeStage)',
        "  ]",
        "",
    ]
    return "\n".join(lines)


def _is_excluded_source(root: pathlib.Path, fp: pathlib.Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    rel = fp.relative_to(root).as_posix()
    name = fp.name
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in patterns)


def _ext_discover_sources(
    root: pathlib.Path,
    scope: str = "all",
    explicit_files: Sequence[str] = (),
    cfg: Optional[SpecConfig] = None,
) -> List[pathlib.Path]:
    if explicit_files:
        out: List[pathlib.Path] = []
        for raw in explicit_files:
            p = pathlib.Path(raw)
            p = p.resolve() if p.is_absolute() else (root / raw).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"source file not found: {raw}")
            out.append(p)
        return out

    eff_cfg = cfg if cfg is not None else load_spec_config(root)
    ext_set = set(eff_cfg.extensions)
    matched_dirs: List[pathlib.Path] = []
    seen_dirs: Set[pathlib.Path] = set()
    for pat in eff_cfg.roots:
        for cand in sorted(root.glob(pat)):
            if cand.is_dir():
                rc = cand.resolve()
                if rc not in seen_dirs:
                    seen_dirs.add(rc)
                    matched_dirs.append(cand)

    if scope == "domain":
        filt = [d for d in matched_dirs if "domain" in d.relative_to(root).as_posix().lower()]
        if filt:
            matched_dirs = filt
    elif scope == "game":
        filt = [
            d for d in matched_dirs
            if any(tok in d.relative_to(root).as_posix().lower() for tok in ("domain", "app"))
        ]
        if filt:
            matched_dirs = filt

    files: List[pathlib.Path] = []
    seen_files: Set[pathlib.Path] = set()
    for d in matched_dirs:
        for fp in sorted(d.rglob("*")):
            if not fp.is_file() or fp.suffix not in ext_set:
                continue
            if _is_excluded_source(root, fp, eff_cfg.exclude):
                continue
            rf = fp.resolve()
            if rf not in seen_files:
                seen_files.add(rf)
                files.append(fp)
    return files


VERBOSE_OUTLINE_FILENAME = "OUTLINE_VERBOSE.txt"
_CG_HS_SKIP_DECL = {
    "module", "import", "data", "newtype", "type", "class", "instance",
    "deriving", "infix", "infixl", "infixr", "foreign", "default", "pattern",
}
_CG_HS_SKIP_IDENT = EXTRACT_HS_RESERVED | {
    "otherwise", "true", "false",
}
_CG_RS_SKIP_CALL = {
    "if", "while", "for", "match", "loop", "return", "let", "fn", "pub", "mut",
    "Some", "None", "Ok", "Err", "vec", "format", "println", "eprintln",
    "write", "writeln", "assert", "assert_eq", "assert_ne", "debug_assert",
    "debug_assert_eq", "panic", "todo", "unimplemented", "unreachable", "matches",
}
_CG_IGNORE_GLOBAL = {
    "id", "go", "min", "max", "abs", "sin", "cos", "tan", "sqrt", "len", "sum",
    "map", "zip", "any", "all", "not", "and", "or", "mod", "div", "rem", "fst",
    "snd", "head", "tail", "init", "last", "null", "elem", "show", "read",
    "pure", "from", "into", "next", "iter", "push", "pop", "get", "set", "new",
    "default", "clone", "copy", "drop", "swap", "take", "skip", "find", "sort",
    "fold", "filter", "clamp", "unwrap", "expect", "ok", "err", "some", "none",
    "insert", "remove", "contains", "is_empty", "as_ref", "to_string",
    "collect", "extend", "clear", "floor", "ceil", "round", "atan2", "log",
    "exp", "pow", "fromIntegral", "realToFrac", "concatMap", "foldl", "foldr",
    "maybe", "either", "lookup", "member", "empty", "singleton", "toList",
    "fromList", "elems", "keys", "length", "reverse", "concat", "zipWith",
    "replicate", "takeWhile", "dropWhile", "span", "break", "elemIndex",
}
_CG_HS_SIG_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\s*::")
_CG_HS_DEF_RE = re.compile(r"^([a-z_][A-Za-z0-9_']*)\b")
_CG_HS_MOD_RE = re.compile(r"^module\s+([A-Z][A-Za-z0-9_.]*)")
_CG_HS_EQ_RE = re.compile(r"(?<![=!<>])=(?![=>])")
_CG_HS_IDENT_RE = re.compile(r"\b([a-z_][A-Za-z0-9_']*)\b")
_CG_RS_FN_ANY_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|const\s+|unsafe\s+)?"
    r"(?:extern\s+\"[^\"]*\"\s+)?fn\s+([a-z_][A-Za-z0-9_]*)\b"
)
_CG_RS_CALL_RE = re.compile(
    r"(?:([A-Za-z0-9_)\]]+)\s*(\.|::)\s*)?([a-z_][A-Za-z0-9_]*)\s*(?:::<[^>]*>)?\s*\("
)
_HS_OP_CHARS = set("!#$%&*+./<=>?@\\^|-~:")


@dataclass
class _SrcFn:
    name: str
    rel_path: str
    mod_label: str
    line_no: int
    raw_calls: List[str] = field(default_factory=list)
    resolved_calls: List[Tuple[str, str]] = field(default_factory=list)


def _cg_strip_hs_comments_and_strings(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    i, n = 0, len(text)
    block_depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "{" and nxt == "-":
                block_depth += 1
                cur.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "}":
                block_depth -= 1
                cur.append("  ")
                i += 2
                continue
            if ch == "\n":
                out.append("".join(cur))
                cur = []
            else:
                cur.append(" ")
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("".join(cur))
                    cur = []
                i += 2
                continue
            if ch == '"':
                in_str = False
                i += 1
                continue
            if ch == "\n":
                in_str = False
                out.append("".join(cur))
                cur = []
                i += 1
                continue
            i += 1
            continue
        if ch == "{" and nxt == "-":
            block_depth = 1
            cur.append("  ")
            i += 2
            continue
        if ch == '"':
            in_str = True
            cur.append('""')
            i += 1
            continue
        if ch == "-" and nxt == "-":
            prev = text[i - 1] if i > 0 else " "
            j = i
            while j < n and text[j] == "-":
                j += 1
            after = text[j] if j < n else "\n"
            if prev not in _HS_OP_CHARS and after not in _HS_OP_CHARS:
                while i < n and text[i] != "\n":
                    i += 1
                continue
        if ch == "\n":
            out.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def _cg_strip_rs_comments_and_strings(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    i, n = 0, len(text)
    in_block = False
    in_str = False
    in_char = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_block:
            if ch == "*" and nxt == "/":
                in_block = False
                cur.append("  ")
                i += 2
                continue
            if ch == "\n":
                out.append("".join(cur))
                cur = []
            else:
                cur.append(" ")
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("".join(cur))
                    cur = []
                i += 2
                continue
            if ch == '"':
                in_str = False
                i += 1
                continue
            if ch == "\n":
                out.append("".join(cur))
                cur = []
                i += 1
                continue
            i += 1
            continue
        if in_char:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'" or ch == "\n":
                in_char = False
                if ch == "\n":
                    out.append("".join(cur))
                    cur = []
            i += 1
            continue
        if ch == "/" and nxt == "*":
            in_block = True
            cur.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == '"':
            in_str = True
            cur.append('""')
            i += 1
            continue
        if ch == "'" and i + 2 < n and (text[i + 2] == "'" or text[i + 1] == "\\"):
            in_char = True
            i += 1
            continue
        if ch == "\n":
            out.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def _cg_hs_rhs_fragment(header_line: str) -> str:
    m_eq = _CG_HS_EQ_RE.search(header_line)
    # Handle guarded equation headers (`f x | cond = rhs`) before checking bare `=`.
    pipe_idx = -1
    for m in re.finditer(r"(?<![|<>=])\|(?![|=])", header_line):
        pipe_idx = m.start()
        break
    if pipe_idx != -1 and (m_eq is None or pipe_idx < m_eq.start()):
        return header_line[pipe_idx + 1 :]
    if m_eq is not None:
        return header_line[m_eq.end() :]
    return ""


def _cg_parse_hs_file(root: pathlib.Path, fp: pathlib.Path) -> List[_SrcFn]:
    rel = fp.relative_to(root).as_posix()
    raw_text = fp.read_text(encoding="utf-8", errors="ignore")
    lines = _cg_strip_hs_comments_and_strings(raw_text)
    mod_label = fp.stem
    for ln in lines:
        mm = _CG_HS_MOD_RE.match(ln)
        if mm:
            mod_label = mm.group(1).rsplit(".", 1)[-1]
            break

    fn_order: List[str] = []
    fn_map: Dict[str, _SrcFn] = {}
    call_sets: Dict[str, Set[str]] = {}

    def _ensure_fn(name: str, line_no: int) -> _SrcFn:
        if name not in fn_map:
            fn_order.append(name)
            fn_map[name] = _SrcFn(name=name, rel_path=rel, mod_label=mod_label, line_no=line_no)
            call_sets[name] = set()
        return fn_map[name]

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[0].isspace():
            i += 1
            continue
        first_tok = stripped.split(None, 1)[0]
        if first_tok in _CG_HS_SKIP_DECL:
            i += 1
            while i < n and (not lines[i].strip() or lines[i][0].isspace()):
                i += 1
            continue
        m_sig = _CG_HS_SIG_RE.match(line)
        if m_sig:
            fname = m_sig.group(1)
            if fname not in _CG_HS_SKIP_DECL and fname not in EXTRACT_HS_RESERVED:
                _ensure_fn(fname, i + 1)
            i += 1
            while i < n and (not lines[i].strip() or lines[i][0].isspace()):
                i += 1
            continue
        m_def = _CG_HS_DEF_RE.match(line)
        if m_def:
            fname = m_def.group(1)
            if fname in _CG_HS_SKIP_DECL or fname in EXTRACT_HS_RESERVED:
                i += 1
                continue
            fn = _ensure_fn(fname, i + 1)
            body_parts = [_cg_hs_rhs_fragment(line)]
            i += 1
            while i < n:
                nxt = lines[i]
                if not nxt.strip():
                    k = i + 1
                    while k < n and not lines[k].strip():
                        k += 1
                    if k >= n or not lines[k][0].isspace():
                        break
                    i = k
                    continue
                if nxt[0].isspace():
                    body_parts.append(nxt)
                    i += 1
                else:
                    break
            body = "\n".join(body_parts)
            # Strip record-dot projections while preserving qualified `Mod.fn` calls.
            body = re.sub(r"(?<![A-Za-z0-9_])([a-z_][A-Za-z0-9_']*)\.[a-z_][A-Za-z0-9_']*", r"\1", body)
            body = re.sub(r"(?<=[)\]])\.[a-z_][A-Za-z0-9_']*", "", body)
            seen = call_sets[fname]
            for ident in _CG_HS_IDENT_RE.findall(body):
                if ident not in _CG_HS_SKIP_IDENT and ident not in seen:
                    seen.add(ident)
                    fn.raw_calls.append(ident)
            continue
        i += 1
    return [fn_map[name] for name in fn_order]


def _cg_parse_rs_file(root: pathlib.Path, fp: pathlib.Path) -> List[_SrcFn]:
    rel = fp.relative_to(root).as_posix()
    raw_text = fp.read_text(encoding="utf-8", errors="ignore")
    no_tests = "\n".join(_ext_strip_rs_tests(raw_text.splitlines()))
    lines = _cg_strip_rs_comments_and_strings(no_tests)
    mod_label = fp.stem

    fn_order: List[str] = []
    fn_map: Dict[str, _SrcFn] = {}
    call_sets: Dict[str, Set[str]] = {}

    i, n = 0, len(lines)
    while i < n:
        m_fn = _CG_RS_FN_ANY_RE.match(lines[i])
        if not m_fn:
            i += 1
            continue
        fname = m_fn.group(1)
        start_line = i + 1
        j = i
        sig_and_body: List[str] = []
        depth = 0
        seen_brace = False
        is_decl_only = False
        while j < n:
            ln = lines[j]
            if not seen_brace:
                brace_pos = ln.find("{")
                semi_pos = ln.find(";")
                if semi_pos != -1 and (brace_pos == -1 or semi_pos < brace_pos):
                    is_decl_only = True
                    j += 1
                    break
            if "{" in ln:
                seen_brace = True
            sig_and_body.append(ln)
            depth += ln.count("{") - ln.count("}")
            j += 1
            if seen_brace and depth <= 0:
                break
        i = max(j, i + 1)
        if is_decl_only or not seen_brace:
            continue
        joined = "\n".join(sig_and_body)
        body = joined[joined.find("{") + 1 : joined.rfind("}")]
        if fname not in fn_map:
            fn_order.append(fname)
            fn_map[fname] = _SrcFn(name=fname, rel_path=rel, mod_label=mod_label, line_no=start_line)
            call_sets[fname] = set()
        fn = fn_map[fname]
        seen = call_sets[fname]
        for m_call in _CG_RS_CALL_RE.finditer(body):
            recv, sep, callee = m_call.group(1), m_call.group(2), m_call.group(3)
            if callee in _CG_RS_SKIP_CALL:
                continue
            if sep == "." and recv != "self":
                continue
            if sep == "::" and recv and recv != "Self":
                token = f"{recv}::{callee}"
                if token not in seen:
                    seen.add(token)
                    fn.raw_calls.append(token)
                continue
            if callee not in seen:
                seen.add(callee)
                fn.raw_calls.append(callee)
    return [fn_map[name] for name in fn_order]


def _cg_build_graph(
    root: pathlib.Path, target_files: Sequence[pathlib.Path]
) -> Tuple[Dict[str, List[_SrcFn]], Dict[Tuple[str, str], _SrcFn]]:
    all_paths: List[pathlib.Path] = []
    seen_paths: Set[pathlib.Path] = set()

    def _add(p: pathlib.Path) -> None:
        rp = p.resolve()
        if rp.is_file() and rp.suffix in (".hs", ".rs") and rp not in seen_paths:
            seen_paths.add(rp)
            all_paths.append(rp)

    for tf in target_files:
        _add(tf)
    for tf in list(target_files):
        parent = tf.resolve().parent
        if parent.is_dir():
            for sib in sorted(parent.glob(f"*{tf.suffix}")):
                _add(sib)
    try:
        for disc in _ext_discover_sources(root, scope="all", explicit_files=()):
            _add(disc)
    except Exception:
        pass

    by_file: Dict[str, List[_SrcFn]] = {}
    fn_map: Dict[Tuple[str, str], _SrcFn] = {}
    global_by_name: Dict[str, List[Tuple[str, str]]] = {}

    for fp in all_paths:
        try:
            fp.relative_to(root)
        except ValueError:
            continue
        fns = _cg_parse_rs_file(root, fp) if fp.suffix == ".rs" else _cg_parse_hs_file(root, fp)
        rel = fp.relative_to(root).as_posix()
        by_file[rel] = fns
        for fn in fns:
            key = (rel, fn.name)
            fn_map[key] = fn
            global_by_name.setdefault(fn.name, []).append(key)

    for rel, fns in by_file.items():
        local_names = {f.name for f in fns}
        for fn in fns:
            resolved: List[Tuple[str, str]] = []
            seen_keys: Set[Tuple[str, str]] = set()
            for callee in fn.raw_calls:
                target_key: Optional[Tuple[str, str]] = None
                if "::" in callee:
                    qual_mod, qual_fn = callee.rsplit("::", 1)
                    if qual_fn in global_by_name:
                        matched = [k for k in global_by_name[qual_fn] if fn_map[k].mod_label == qual_mod]
                        if matched:
                            target_key = matched[0]
                elif callee in local_names:
                    target_key = (rel, callee)
                elif len(callee) > 2 and callee not in _CG_IGNORE_GLOBAL and callee in global_by_name:
                    target_key = global_by_name[callee][0]
                if target_key is not None and target_key not in seen_keys:
                    seen_keys.add(target_key)
                    resolved.append(target_key)
            fn.resolved_calls = resolved

    return by_file, fn_map


def _cg_render_file_tree(
    rel_path: str,
    by_file: Dict[str, List[_SrcFn]],
    fn_map: Dict[Tuple[str, str], _SrcFn],
) -> List[str]:
    fns = by_file.get(rel_path)
    if fns is None:
        return [f"  - (target not parsed: {rel_path})"]
    if not fns:
        return ["  - (re-export facade / 0 local functions)"]

    called_locally: Set[str] = set()
    for fn in fns:
        for crel, cname in fn.resolved_calls:
            if crel == rel_path and cname != fn.name:
                called_locally.add(cname)
    roots = [f for f in fns if f.name not in called_locally] or list(fns)

    lines: List[str] = []
    seen: Set[Tuple[str, str]] = set()

    def _walk(key: Tuple[str, str], indent: int, stack: Set[Tuple[str, str]]) -> None:
        fn = fn_map[key]
        label = fn.name if key[0] == rel_path else f"{fn.mod_label}.{fn.name}"
        prefix = "  " * indent
        if key in stack:
            lines.append(f"{prefix}- {label} [CYCLE]")
            return
        if not fn.resolved_calls:
            tag = "ENTRY / TERMINAL" if indent == 1 else "TERMINAL"
            lines.append(f"{prefix}- {label} [{tag}]")
            return
        if key in seen:
            lines.append(f"{prefix}- {label} [SEEN]")
            return
        seen.add(key)
        lines.append(f"{prefix}- {label} [ENTRY]" if indent == 1 else f"{prefix}- {label}")
        next_stack = stack | {key}
        for ckey in fn.resolved_calls:
            _walk(ckey, indent + 1, next_stack)

    for root_fn in roots:
        _walk((rel_path, root_fn.name), 1, set())
    return lines


def _resolve_sync_anchors_in_text(
    root: pathlib.Path,
    text: str,
    allow_backfill: bool,
) -> Tuple[str, bool, List[str]]:
    lines = text.splitlines()
    had_trailing_nl = text.endswith("\n")
    target_paths: List[str] = []
    for ln in lines:
        mt = META_TARGET_RE.match(ln)
        if mt:
            target_paths.append(mt.group(1).strip())
    has_live_target = any((root / p).is_file() for p in target_paths)

    out_lines: List[str] = []
    notes: List[str] = []
    changed = False
    for ln in lines:
        mt = META_TARGET_RE.match(ln)
        if mt and has_live_target:
            tpath = mt.group(1).strip()
            if not (root / tpath).is_file():
                changed = True
                notes.append(f"removed dead @target {tpath}")
                continue
        ma = META_ANCHOR_RE.match(ln)
        if ma:
            apath = ma.group(1).strip()
            raw_syms = [s.strip() for s in ma.group(2).split(",") if s.strip()]
            tgt = root / apath
            if not tgt.is_file():
                changed = True
                notes.append(f"removed dead @anchor file {apath}")
                continue
            body = tgt.read_text(encoding="utf-8", errors="ignore")
            kept = [s for s in raw_syms if re.search(rf"\b{re.escape(s)}\b", body)]
            dropped = [s for s in raw_syms if s not in kept]
            final = list(kept)
            if tgt.suffix in (".rs", ".hs") and ((not kept and dropped) or allow_backfill):
                parsed = (
                    _ext_parse_rs(root, tgt, set()) if tgt.suffix == ".rs" else _ext_parse_hs(root, tgt, set())
                )
                for cand in parsed.anchors:
                    if cand not in final:
                        final.append(cand)
                    if len(final) >= 12:
                        break
            if final != raw_syms:
                changed = True
                if not final:
                    notes.append(f"removed empty @anchor for {apath}")
                    continue
                if dropped:
                    notes.append(f"pruned {', '.join(dropped)} in {apath}")
                added = [s for s in final if s not in raw_syms]
                if added:
                    notes.append(f"added {', '.join(added)} in {apath}")
                out_lines.append(f"-- @anchor: {apath} :: {', '.join(final)}")
                continue
        out_lines.append(ln)
    new_text = "\n".join(out_lines) + ("\n" if had_trailing_nl else "")
    return new_text, changed, notes


def _build_source_spec_map(
    root: pathlib.Path,
    cfg: Optional[SpecConfig] = None,
    scope: str = "all",
) -> Tuple[Dict[str, pathlib.Path], Dict[str, str]]:
    eff_cfg = cfg if cfg is not None else load_spec_config(root)
    spec_dir = root / eff_cfg.spec_dir
    sources = _ext_discover_sources(root, scope=scope, explicit_files=(), cfg=eff_cfg)
    used_mods: Set[str] = {"SpecPrelude", ENTRY_MODULE_NAME}
    mod_to_src: Dict[str, pathlib.Path] = {}
    spec_rel_to_src_rel: Dict[str, str] = {}
    for fp in sources:
        rel = fp.relative_to(root).as_posix()
        hs_module, _ = _ext_hierarchical_module(rel, used_mods, strip_dirs=eff_cfg.strip_dirs)
        mod_to_src[hs_module] = fp
        spec_rel = (spec_dir / _module_to_rel_path(hs_module)).relative_to(root).as_posix()
        spec_rel_to_src_rel[spec_rel] = rel
    return mod_to_src, spec_rel_to_src_rel


def _resolve_is_pure_auto_spec(
    m: SpecModule,
    is_rust: Optional[bool] = None,
) -> bool:
    if m.sync_mode == "declarative":
        return False
    if any(imp != "SpecPrelude" for imp in m.imports):
        return False
    for fn in m.functions.values():
        if _resolve_is_auto_leaf_stub(fn, is_rust):
            continue
        if (
            fn.status == "LEAF"
            and fn.signature == f"{fn.name} :: String -> String"
            and fn.name.startswith("step")
            and fn.leaf_intent.startswith("Reverse-extracted outline for ")
        ):
            continue
        return False
    return True


def _resolve_is_auto_outline(outline_mod: Optional[SpecModule], outline_text: str) -> bool:
    if outline_mod is None:
        return True
    fn_names = set(outline_mod.functions.keys())
    if not fn_names.issubset({"main", "specExamples"}):
        return False
    main_fn = outline_mod.functions.get("main")
    if main_fn is None:
        return False
    is_auto_main = main_fn.status == "LEAF" or (
        "-- | Auto-extracted top-level Super Header outline." in outline_text
    )
    if not is_auto_main:
        return False
    ex_fn = outline_mod.functions.get("specExamples")
    if ex_fn is not None:
        labels = set(re.findall(r'\(\s*"([^"]+)"\s*,', ex_fn.raw_text))
        if not labels.issubset({"outline:init", "entry:main(leaf)"}):
            return False
    return True


def _resolve_sync_pure_auto(
    root: pathlib.Path,
    m: SpecModule,
    orig_text: str,
    primary_tgt: str,
    cfg: SpecConfig,
) -> Tuple[str, bool, List[str]]:
    tgt = root / primary_tgt
    is_rust = tgt.suffix == ".rs"
    parsed = (
        _ext_parse_rs(root, tgt, set(), strip_dirs=cfg.strip_dirs)
        if is_rust
        else _ext_parse_hs(root, tgt, set(), strip_dirs=cfg.strip_dirs)
    )
    parsed.hs_module = m.module_name
    new_text = _ext_render_module(parsed, is_rust, max_loc=cfg.max_loc)
    if new_text == orig_text:
        return orig_text, False, []

    new_mod = parse_spec_text(m.rel_path, new_text)
    old_t = m.types
    new_t = new_mod.types
    t_add = [k for k in new_t if k not in old_t]
    t_del = [k for k in old_t if k not in new_t]
    t_mod = [k for k in new_t if k in old_t and new_t[k].raw_text != old_t[k].raw_text]

    old_f = m.functions
    new_f = new_mod.functions
    f_add = [k for k in new_f if k not in old_f]
    f_del = [k for k in old_f if k not in new_f]
    f_mod = [k for k in new_f if k in old_f and new_f[k].leaf_intent != old_f[k].leaf_intent]

    notes: List[str] = []
    if t_add:
        notes.append(f"+type {', '.join(t_add)}")
    if t_del:
        notes.append(f"-type {', '.join(t_del)}")
    if t_mod:
        notes.append(f"~type {', '.join(t_mod)}")
    if f_add:
        notes.append(f"+fn {', '.join(f_add)}")
    if f_del:
        notes.append(f"-fn {', '.join(f_del)}")
    if f_mod:
        notes.append(f"~fn {', '.join(f_mod)}")
    if not notes:
        notes.append("anchors synced")
    return new_text, True, notes


def _resolve_edit_exports(
    text: str,
    remove_names: Set[str],
    add_names: Sequence[str],
) -> str:
    if not remove_names and not add_names:
        return text
    mod_match = re.search(r"^module\s+([A-Z][A-Za-z0-9_.]*)", text, re.MULTILINE)
    if not mod_match:
        return text
    mod_name = mod_match.group(1)
    pos = mod_match.end()
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if text[pos : pos + 5] == "where" and (pos + 5 == n or not (text[pos + 5].isalnum() or text[pos + 5] == "_")):
        return text
    if pos >= n or text[pos] != "(":
        return text

    open_idx = pos
    depth = 0
    close_idx = -1
    for i in range(open_idx, n):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    if close_idx == -1:
        return text

    after_idx = close_idx + 1
    while after_idx < n and text[after_idx].isspace():
        after_idx += 1
    if not (
        text[after_idx : after_idx + 5] == "where"
        and (after_idx + 5 == n or not (text[after_idx + 5].isalnum() or text[after_idx + 5] == "_"))
    ):
        return text

    inner = text[open_idx + 1 : close_idx]
    is_multiline = "\n" in inner
    items: List[str] = []
    cur_chars: List[str] = []
    depth = 0
    for ch in inner:
        if ch == "(":
            depth += 1
            cur_chars.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur_chars.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(cur_chars).strip()
            if item:
                items.append(item)
            cur_chars = []
        else:
            cur_chars.append(ch)
    tail = "".join(cur_chars).strip()
    if tail:
        items.append(tail)

    def _item_ident(it: str) -> str:
        clean = re.sub(r"--[^\n]*", "", it).strip()
        m_id = re.match(r"^([a-zA-Z_][A-Za-z0-9_']*)", clean)
        return m_id.group(1) if m_id else clean

    kept_items: List[str] = []
    kept_idents: Set[str] = set()
    for it in items:
        ident = _item_ident(it)
        if ident in remove_names:
            continue
        kept_items.append(it)
        kept_idents.add(ident)
    for name in add_names:
        if name not in kept_idents:
            kept_items.append(name)
            kept_idents.add(name)

    if is_multiline:
        if kept_items:
            exp_block = "\n  ( " + "\n  , ".join(kept_items) + "\n  )\n"
        else:
            exp_block = " ()\n"
        new_hdr = f"module {mod_name}{exp_block}where"
    else:
        new_hdr = f"module {mod_name} ({', '.join(kept_items)}) where"
    return text[: mod_match.start()] + new_hdr + text[after_idx + 5 :]


def _resolve_is_auto_leaf_stub(fn: DeclSpec, is_rust: Optional[bool] = None) -> bool:
    if fn.status != "LEAF":
        return False
    if fn.signature != f"{fn.name} :: String -> String":
        return False
    is_rs_summary = bool(re.match(r"^[a-z_][A-Za-z0-9_]*:\s", fn.leaf_intent))
    is_hs_summary = "::" in fn.leaf_intent
    if is_rust is True:
        return is_rs_summary
    if is_rust is False:
        return is_hs_summary
    return is_rs_summary or is_hs_summary


def _resolve_remove_top_level_fn(lines: List[str], fn_name: str) -> List[str]:
    out: List[str] = []
    sig_re = re.compile(rf"^{re.escape(fn_name)}\s*::")
    def_re = re.compile(rf"^{re.escape(fn_name)}\b")
    i = 0
    n = len(lines)
    removed_any = False
    while i < n:
        ln = lines[i]
        if (not ln[:1].isspace()) and (sig_re.match(ln) or def_re.match(ln)):
            removed_any = True
            i += 1
            while i < n:
                nxt = lines[i]
                if not nxt.strip():
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j >= n or not lines[j][:1].isspace():
                        break
                    i += 1
                elif nxt[:1].isspace():
                    i += 1
                else:
                    break
            continue
        out.append(ln)
        i += 1
    if not removed_any:
        return lines
    collapsed: List[str] = []
    blank_run = 0
    for ln in out:
        if not ln.strip():
            blank_run += 1
            if blank_run <= 1:
                collapsed.append(ln)
        else:
            blank_run = 0
            collapsed.append(ln)
    while collapsed and not collapsed[-1].strip():
        collapsed.pop()
    return collapsed


def _resolve_ensure_leaf_on_import(text: str, need_leaf_on: bool) -> str:
    lines = text.splitlines()
    had_nl = text.endswith("\n")
    imp_re = re.compile(r"^import\s+SpecPrelude\s*\(([^)]*)\)\s*$")
    if need_leaf_on:
        for i, ln in enumerate(lines):
            mi = imp_re.match(ln)
            if mi:
                names = [s.strip() for s in mi.group(1).split(",") if s.strip()]
                if "leafOn" not in names:
                    names.append("leafOn")
                    lines[i] = f"import SpecPrelude ({', '.join(names)})"
                return "\n".join(lines) + ("\n" if had_nl else "")
            if re.match(r"^import\s+SpecPrelude\s*$", ln):
                return text
        insert_at = len(lines)
        for i, ln in enumerate(lines):
            if ln.strip() == "where" or re.search(r"\bwhere\s*$", ln):
                insert_at = i + 1
                break
        if insert_at < len(lines) and lines[insert_at].strip() == "":
            insert_at += 1
        lines.insert(insert_at, "import SpecPrelude (leafOn)")
        return "\n".join(lines) + ("\n" if had_nl else "")

    # Remove unused `leafOn` import if no longer referenced in the body.
    body_start = 0
    for i, ln in enumerate(lines):
        if ln.startswith("import "):
            body_start = i + 1
    body_code = strip_hs_comments_and_strings("\n".join(lines[body_start:]), strip_strings=True)
    if re.search(r"\bleafOn\b", body_code):
        return text
    new_lines: List[str] = []
    for ln in lines:
        mi = imp_re.match(ln)
        if mi:
            names = [s.strip() for s in mi.group(1).split(",") if s.strip() and s.strip() != "leafOn"]
            if names:
                new_lines.append(f"import SpecPrelude ({', '.join(names)})")
            continue
        new_lines.append(ln)
    return "\n".join(new_lines) + ("\n" if had_nl else "")


def _resolve_sync_custom_body(
    root: pathlib.Path,
    m: SpecModule,
    cur_text: str,
    primary_tgt: str,
    outline_text: str,
    cfg: SpecConfig,
) -> Tuple[str, bool, List[str]]:
    tgt = root / primary_tgt
    is_rust = tgt.suffix == ".rs"
    parsed = (
        _ext_parse_rs(root, tgt, set(), strip_dirs=cfg.strip_dirs)
        if is_rust
        else _ext_parse_hs(root, tgt, set(), strip_dirs=cfg.strip_dirs)
    )
    parsed.hs_module = m.module_name
    ext_by_hs = {ef.hs_name: ef for ef in parsed.fns}
    cur_mod = parse_spec_text(m.rel_path, cur_text)

    notes: List[str] = []
    remove_names: Set[str] = set()
    add_names: List[str] = []
    body_changed = False
    had_nl = cur_text.endswith("\n")
    lines = cur_text.splitlines()

    # 1. Modify & Delete existing auto-generated leafOn stubs (never touch EXPANDED or custom notes).
    for fn in list(cur_mod.functions.values()):
        if not _resolve_is_auto_leaf_stub(fn, is_rust):
            continue
        if fn.name in ext_by_hs:
            ef = ext_by_hs[fn.name]
            expected_lit = _ext_hs_str(ef.summary)
            if f'"{fn.leaf_intent}"' != expected_lit:
                new_def = f"{ef.hs_name} ctx = leafOn ctx {expected_lit}"
                pat = re.compile(rf"^{re.escape(fn.name)}\s+[A-Za-z0-9_']+\s*=\s*leafOn\b")
                replaced = False
                for idx, ln in enumerate(lines):
                    if pat.match(ln):
                        lines[idx] = new_def
                        replaced = True
                        break
                if replaced:
                    notes.append(f"updated {fn.name}")
                    body_changed = True
        else:
            ref_re = re.compile(rf"\b{re.escape(fn.name)}\b")
            used_elsewhere = any(
                other.name != fn.name and ref_re.search(other.raw_text)
                for other in cur_mod.functions.values()
            )
            used_in_outline = bool(ref_re.search(outline_text))
            if not used_elsewhere and not used_in_outline:
                new_lines = _resolve_remove_top_level_fn(lines, fn.name)
                if new_lines != lines:
                    lines = new_lines
                    remove_names.add(fn.name)
                    notes.append(f"removed {fn.name}")
                    body_changed = True

    # 2. Add new auto-leaf stubs for uncovered functions (stay within max_loc budget when set).
    added_any = False
    budget = (
        max(1, min(cfg.max_loc, EXTRACT_MAX_LOC if cfg.max_loc >= MAX_SPEC_LOC else cfg.max_loc))
        if cfg.max_loc > 0
        else None
    )
    for ef in parsed.fns:
        candidates = {ef.hs_name, ef.src_name, _ext_camel(ef.src_name)}
        if any(c in cur_mod.functions for c in candidates):
            continue
        if budget is not None and len(lines) + 3 > budget:
            continue
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"{ef.hs_name} :: String -> String")
        lines.append(f"{ef.hs_name} ctx = leafOn ctx {_ext_hs_str(ef.summary)}")
        add_names.append(ef.hs_name)
        notes.append(f"added {ef.hs_name}")
        body_changed = True
        added_any = True

    if not body_changed:
        return cur_text, False, []

    new_text = "\n".join(lines) + ("\n" if had_nl else "")
    new_text = _resolve_edit_exports(new_text, remove_names, add_names)
    new_text = _resolve_ensure_leaf_on_import(new_text, need_leaf_on=added_any)
    return new_text, new_text != cur_text, notes


def _render_verbose_outline_text(
    root: pathlib.Path,
    scope: str,
    entries: Sequence[Tuple[str, str]],
) -> str:
    target_paths = [(root / rel).resolve() for _, rel in entries if (root / rel).is_file()]
    by_file, fn_map = _cg_build_graph(root, target_paths)
    v_lines = [
        "# Auto-generated by `spec_tool.py extract --verbose`",
        f"# scope={scope} files={len(entries)}",
        "",
    ]
    for hs_module, rel in entries:
        v_lines.append(f"=== {hs_module} ({rel}) ===")
        v_lines.extend(_cg_render_file_tree(rel, by_file, fn_map))
        v_lines.append("")
    return "\n".join(v_lines).rstrip() + "\n"


def cmd_resolve(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    scope: str = "all",
    dry_run: bool = False,
    verbose: bool = False,
    verify: bool = True,
    cfg: Optional[SpecConfig] = None,
) -> int:
    eff_cfg = cfg if cfg is not None else load_spec_config(root)
    existing_hs = (
        [p for p in sorted(spec_dir.rglob("*.hs")) if p.name != PRELUDE_NAME]
        if spec_dir.is_dir()
        else []
    )
    if not existing_hs:
        if dry_run:
            print(f"[DRY-RUN] [BOOTSTRAP] empty spec dir -> extract --scope {scope}")
            print("[spec-resolve:PASS] changes=1 dry_run=True added=0 pruned=0 synced=0")
            return 0
        return cmd_extract(root, spec_dir, scope=scope, force=False, verify=verify, verbose=verbose, cfg=eff_cfg)

    prelude_path = spec_dir / PRELUDE_NAME
    actions: List[Tuple[str, str]] = []
    added_cnt = 0
    pruned_cnt = 0
    synced_cnt = 0
    if not prelude_path.is_file():
        actions.append(("ADD", f"{spec_dir.relative_to(root).as_posix()}/{PRELUDE_NAME}"))
        added_cnt += 1
        if not dry_run:
            prelude_path.write_text(EXTRACT_PRELUDE_SRC, encoding="utf-8")

    sources = _ext_discover_sources(root, scope, explicit_files=(), cfg=eff_cfg)
    mod_to_src, _ = _build_source_spec_map(root, cfg=eff_cfg, scope="all")
    mods = load_spec_modules(root, spec_dir)
    outline_mod: Optional[SpecModule] = None
    spec_mods: List[SpecModule] = []
    for m in mods:
        if m.module_name == "SpecPrelude":
            continue
        if m.module_name == ENTRY_MODULE_NAME:
            outline_mod = m
        else:
            spec_mods.append(m)

    def _match_source(m: SpecModule) -> Optional[pathlib.Path]:
        mapped = mod_to_src.get(m.module_name)
        if mapped is not None and mapped.is_file():
            return mapped
        for t in m.targets:
            cand = root / t
            if cand.is_file():
                return cand
        return None

    # Phase A: prune ONLY pure auto-extracted orphans (preserve hand-written conceptual specs).
    surviving_mods: List[SpecModule] = []
    pruned_mod_names: List[str] = []
    for m in spec_mods:
        matched_src = _match_source(m)
        if matched_src is None:
            if m.sync_mode == "declarative":
                surviving_mods.append(m)
                continue
            is_auto_orphan = _resolve_is_pure_auto_spec(m) and (
                bool(m.functions) or not m.types or bool(m.targets)
            )
            if is_auto_orphan:
                actions.append(("PRUNE-ORPHAN", m.rel_path))
                pruned_cnt += 1
                pruned_mod_names.append(m.module_name)
                if not dry_run:
                    orphan_fp = root / m.rel_path
                    orphan_fp.unlink()
                    _prune_empty_parent_dirs(orphan_fp, spec_dir)
                continue
        surviving_mods.append(m)

    # Phase B: sync surviving specs (full pure-Haskell sync & migration for pure auto specs;
    # zoom-preserving sync for custom specs; conceptual specs with no matching source stay untouched).
    outline_path = spec_dir / f"{ENTRY_MODULE_NAME}.hs"
    outline_text = outline_path.read_text(encoding="utf-8") if outline_path.is_file() else ""
    active_entries: List[Tuple[str, str, str]] = []  # (sort_key, hs_module, rel_target)
    covered_targets: Set[str] = set()
    used_mods: Set[str] = {"SpecPrelude", ENTRY_MODULE_NAME}
    for m in surviving_mods:
        used_mods.add(m.module_name)
        fp = root / m.rel_path
        orig_text = fp.read_text(encoding="utf-8")
        for t in m.targets:
            covered_targets.add(t)
        matched_src = _match_source(m)
        if matched_src is None:
            active_entries.append((m.rel_path, m.module_name, m.rel_path))
            continue
        primary_tgt = matched_src.relative_to(root).as_posix()
        covered_targets.add(primary_tgt)
        if m.sync_mode == "declarative":
            anc_text, anc_changed, anc_notes = _resolve_sync_anchors_in_text(
                root, orig_text, allow_backfill=False
            )
            if anc_changed:
                detail = f"{m.rel_path} ({'; '.join(anc_notes)})" if anc_notes else m.rel_path
                actions.append(("SYNC-ANCHOR", detail))
                synced_cnt += 1
                if not dry_run:
                    fp.write_text(anc_text, encoding="utf-8")
            active_entries.append((primary_tgt, m.module_name, primary_tgt))
            continue
        is_rust = matched_src.suffix == ".rs"
        eff_mod_name = m.module_name
        if _resolve_is_pure_auto_spec(m, is_rust=is_rust):
            canon_mod, canon_domain = _ext_hierarchical_module(primary_tgt, set(), strip_dirs=eff_cfg.strip_dirs)
            canon_path = spec_dir / _module_to_rel_path(canon_mod)
            if canon_path.resolve() != fp.resolve() and not canon_path.exists() and canon_mod not in used_mods:
                parsed = (
                    _ext_parse_rs(root, matched_src, set(), strip_dirs=eff_cfg.strip_dirs)
                    if is_rust
                    else _ext_parse_hs(root, matched_src, set(), strip_dirs=eff_cfg.strip_dirs)
                )
                parsed.hs_module = canon_mod
                parsed.spec_domain = canon_domain
                new_text = _ext_render_module(parsed, is_rust, max_loc=eff_cfg.max_loc)
                canon_rel = canon_path.relative_to(root).as_posix()
                actions.append(("MOVE", f"{m.rel_path} -> {canon_rel}"))
                synced_cnt += 1
                used_mods.discard(m.module_name)
                used_mods.add(canon_mod)
                eff_mod_name = canon_mod
                if not dry_run:
                    canon_path.parent.mkdir(parents=True, exist_ok=True)
                    canon_path.write_text(new_text, encoding="utf-8")
                    fp.unlink()
                    _prune_empty_parent_dirs(fp, spec_dir)
            else:
                new_text, changed, notes = _resolve_sync_pure_auto(root, m, orig_text, primary_tgt, eff_cfg)
                if changed:
                    detail = f"{m.rel_path} ({'; '.join(notes)})" if notes else m.rel_path
                    actions.append(("MODIFY", detail))
                    synced_cnt += 1
                    if not dry_run:
                        fp.write_text(new_text, encoding="utf-8")
        else:
            anc_text, anc_changed, anc_notes = _resolve_sync_anchors_in_text(
                root, orig_text, allow_backfill=False
            )
            body_changed = False
            body_notes: List[str] = []
            final_text = anc_text
            if matched_src.suffix in (".rs", ".hs"):
                final_text, body_changed, body_notes = _resolve_sync_custom_body(
                    root, m, anc_text, primary_tgt, outline_text, eff_cfg
                )
            if body_changed or anc_changed:
                all_notes = anc_notes + body_notes
                tag = "MODIFY" if body_changed else "SYNC-ANCHOR"
                detail = f"{m.rel_path} ({'; '.join(all_notes)})" if all_notes else m.rel_path
                actions.append((tag, detail))
                synced_cnt += 1
                if not dry_run:
                    fp.write_text(final_text, encoding="utf-8")
        active_entries.append((primary_tgt, eff_mod_name, primary_tgt))

    # Phase C: generate new specs for uncovered source files.
    new_ext_mods: List[_ExtModule] = []
    for fp in sources:
        rel = fp.relative_to(root).as_posix()
        if rel in covered_targets:
            continue
        is_rust = fp.suffix == ".rs"
        ext_mod = (
            _ext_parse_rs(root, fp, used_mods, strip_dirs=eff_cfg.strip_dirs)
            if is_rust
            else _ext_parse_hs(root, fp, used_mods, strip_dirs=eff_cfg.strip_dirs)
        )
        new_ext_mods.append(ext_mod)
        out_path = spec_dir / _module_to_rel_path(ext_mod.hs_module)
        out_rel = out_path.relative_to(root).as_posix()
        actions.append(("ADD", f"{out_rel} (from {rel})"))
        added_cnt += 1
        if not dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_ext_render_module(ext_mod, is_rust, max_loc=eff_cfg.max_loc), encoding="utf-8")
        active_entries.append((rel, ext_mod.hs_module, rel))

    active_entries.sort(key=lambda e: e[0])

    # Phase D: safely sync Outline.hs (regenerate only auto-managed outlines).
    outline_rel = (
        outline_mod.rel_path
        if outline_mod is not None
        else outline_path.relative_to(root).as_posix()
    )
    outline_text = outline_path.read_text(encoding="utf-8") if outline_path.is_file() else ""
    if _resolve_is_auto_outline(outline_mod, outline_text) and active_entries:
        default_target = CONFIG_FILENAME if (root / CONFIG_FILENAME).is_file() else active_entries[0][2]
        new_outline_text = _ext_render_outline((), default_target)
        if new_outline_text != outline_text:
            actions.append(("SYNC-OUTLINE", outline_rel))
            synced_cnt += 1
            if not dry_run:
                outline_path.write_text(new_outline_text, encoding="utf-8")
    elif outline_path.is_file():
        new_outline_text, changed, notes = _resolve_sync_anchors_in_text(root, outline_text, allow_backfill=False)
        if changed:
            detail = f"{outline_rel} ({'; '.join(notes)})" if notes else outline_rel
            actions.append(("SYNC-OUTLINE", detail))
            synced_cnt += 1
            if not dry_run:
                outline_path.write_text(new_outline_text, encoding="utf-8")
        for pmod in pruned_mod_names:
            if re.search(rf"\b{re.escape(pmod)}\b", new_outline_text):
                print(f"[WARN] hand-written {outline_rel} still imports pruned orphan `{pmod}`")

    # Phase E: refresh OUTLINE_VERBOSE.txt only when explicitly requested.
    if verbose:
        verbose_path = spec_dir / VERBOSE_OUTLINE_FILENAME
        v_entries = [(hs_mod, rel_tgt) for _, hs_mod, rel_tgt in active_entries if (root / rel_tgt).is_file()]
        new_v_text = _render_verbose_outline_text(root, scope, v_entries)
        old_v_text = verbose_path.read_text(encoding="utf-8") if verbose_path.is_file() else ""
        if new_v_text != old_v_text:
            actions.append(("SYNC-VERBOSE", verbose_path.relative_to(root).as_posix()))
            synced_cnt += 1
            if not dry_run:
                verbose_path.write_text(new_v_text, encoding="utf-8")

    prefix = "[DRY-RUN] " if dry_run else ""
    if not actions:
        print(f"{prefix}[spec-resolve:CLEAN] no drift detected")
    else:
        for tag, detail in actions:
            print(f"{prefix}[{tag}] {detail}")
    print(
        f"[spec-resolve:PASS] changes={len(actions)} dry_run={dry_run} "
        f"added={added_cnt} pruned={pruned_cnt} synced={synced_cnt}"
    )

    if verify and not dry_run:
        return cmd_check(root, spec_dir, no_ghc=False, max_loc=eff_cfg.max_loc)
    return 0


def cmd_extract(
    root: pathlib.Path,
    out_dir: pathlib.Path,
    scope: str = "all",
    explicit_files: Sequence[str] = (),
    force: bool = False,
    verify: bool = False,
    verbose: bool = False,
    cfg: Optional[SpecConfig] = None,
) -> int:
    eff_cfg = cfg if cfg is not None else load_spec_config(root)
    if out_dir.exists() and list(out_dir.rglob("*.hs")) and not force:
        print(
            f"[spec-extract:ERR] {out_dir} already contains .hs files. "
            "Use --out-dir tmp/extracted_spec to preview or --force to overwrite.",
            file=sys.stderr,
        )
        return 1
    try:
        sources = _ext_discover_sources(root, scope, explicit_files, cfg=eff_cfg)
    except FileNotFoundError as exc:
        print(f"[spec-extract:ERR] {exc}", file=sys.stderr)
        return 1
    if not sources:
        print("[spec-extract:ERR] no source files matched selection", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for old in list(out_dir.rglob("*.hs")):
            old.unlink()
            _prune_empty_parent_dirs(old, out_dir)
        if not verbose:
            stale_verbose = out_dir / VERBOSE_OUTLINE_FILENAME
            if stale_verbose.is_file():
                stale_verbose.unlink()

    (out_dir / "SpecPrelude.hs").write_text(EXTRACT_PRELUDE_SRC, encoding="utf-8")
    used_mods: Set[str] = {"SpecPrelude", "Outline"}
    mods: List[_ExtModule] = []
    for fp in sources:
        is_rust = fp.suffix == ".rs"
        mod = (
            _ext_parse_rs(root, fp, used_mods, strip_dirs=eff_cfg.strip_dirs)
            if is_rust
            else _ext_parse_hs(root, fp, used_mods, strip_dirs=eff_cfg.strip_dirs)
        )
        mods.append(mod)
        out_path = out_dir / _module_to_rel_path(mod.hs_module)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_ext_render_module(mod, is_rust, max_loc=eff_cfg.max_loc), encoding="utf-8")

    default_target = CONFIG_FILENAME if (root / CONFIG_FILENAME).is_file() else mods[0].rel_path
    (out_dir / "Outline.hs").write_text(
        _ext_render_outline(sorted(mods, key=lambda m: m.rel_path), default_target),
        encoding="utf-8",
    )
    verbose_msg = ""
    if verbose:
        by_file, fn_map = _cg_build_graph(root, sources)
        v_lines = [
            "# Auto-generated by `spec_tool.py extract --verbose`",
            f"# scope={scope} files={len(mods)}",
            "",
        ]
        for m in mods:
            v_lines.append(f"=== {m.hs_module} ({m.rel_path}) ===")
            v_lines.extend(_cg_render_file_tree(m.rel_path, by_file, fn_map))
            v_lines.append("")
        verbose_path = out_dir / VERBOSE_OUTLINE_FILENAME
        verbose_path.write_text("\n".join(v_lines).rstrip() + "\n", encoding="utf-8")
        verbose_msg = f" + {VERBOSE_OUTLINE_FILENAME}"
    print(f"[spec-extract:PASS] files={len(mods) + 2}{verbose_msg} scope={scope} -> {out_dir}")
    if verify:
        for rc in (
            cmd_check(root, out_dir, no_ghc=False, max_loc=eff_cfg.max_loc),
            cmd_outline(root, out_dir, file_filter=None, as_json=False, expand_imports=False),
            cmd_run(root, out_dir),
        ):
            if rc != 0:
                return rc
    return 0


def cmd_build(root: pathlib.Path, spec_dir: pathlib.Path, out_bin: Optional[pathlib.Path] = None) -> int:
    files, hits = _audit_all_specs(root, spec_dir)
    if hits:
        print("[spec-build:FAIL]")
        for h in hits:
            print("  " + h)
        return 1
    mods = load_spec_modules(root, spec_dir)
    non_prelude = [m.module_name for m in mods if m.module_name != "SpecPrelude"]
    import_lines = [f"import qualified {name} ()" for name in non_prelude]
    main_src = "\n".join(
        [
            "module SpecRunnerMain (specRunnerMain) where",
            *import_lines,
            "",
            "specRunnerMain :: IO ()",
            "specRunnerMain = pure ()",
            "",
        ]
    )
    ok, elapsed_ms, bin_size, detail = _compile_and_link_runner(root, spec_dir, main_src, out_bin=out_bin)
    if not ok:
        print("[spec-build:FAIL]")
        for line in detail.splitlines():
            print("  " + line)
        return 1
    extra = f" out={out_bin}" if out_bin is not None else ""
    print(f"[spec-build:PASS] files={len(files)} binary_bytes={bin_size} elapsed_ms={elapsed_ms:.1f} leaked=0{extra}")
    return 0


def _runner_helpers_hs() -> List[str]:
    return [
        "import Control.Exception (SomeException, displayException, evaluate, try)",
        "import Data.List (isInfixOf)",
        "import System.Exit (exitFailure)",
        "",
        "forceStr :: String -> IO String",
        "forceStr s = evaluate (foldr seq () s) >> pure s",
        "",
        "evalCase :: String -> String -> IO String",
        "evalCase label raw = do",
        "  res <- try @SomeException (forceStr raw)",
        "  case res of",
        "    Right val -> do",
        '      putStrLn ("[EVAL] " <> label <> " => " <> val)',
        '      pure "EVAL"',
        "    Left ex -> do",
        "      let firstLine = case lines (displayException ex) of",
        "            (l : _) -> l",
        "            [] -> displayException ex",
        '      if "SPEC_LEAF:" `isInfixOf` firstLine',
        "        then do",
        '          putStrLn ("[LEAF] " <> label <> " => " <> firstLine)',
        '          pure "LEAF"',
        "        else do",
        '          putStrLn ("[ERROR] " <> label <> " => " <> firstLine)',
        '          pure "ERROR"',
    ]


def cmd_run(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    expr: Optional[str] = None,
    module: Optional[str] = None,
) -> int:
    _, hits = _audit_all_specs(root, spec_dir)
    if hits:
        print("[spec-run:FAIL]")
        for h in hits:
            print("  " + h)
        return 1

    mods = load_spec_modules(root, spec_dir)
    by_name = {m.module_name: m for m in mods}

    if expr is not None:
        if module is not None:
            if module not in by_name:
                print(f"[spec-run:FAIL] unknown module: {module}")
                return 1
            imports = (["import SpecPrelude"] if ("SpecPrelude" in by_name and module != "SpecPrelude") else []) + [
                f"import {module}"
            ]
        else:
            imports = [f"import {m.module_name}" for m in mods]
        main_src = "\n".join(
            [
                "{-# OPTIONS_GHC -Wno-unused-imports #-}",
                "{-# LANGUAGE TypeApplications #-}",
                "module SpecRunnerMain (specRunnerMain) where",
                *imports,
                *_runner_helpers_hs(),
                "",
                "specRunnerMain :: IO ()",
                "specRunnerMain = do",
                f"  tag <- evalCase {_hs_str(expr)} (show ({expr}))",
                '  if tag == "ERROR" then exitFailure else pure ()',
                "",
            ]
        )
    else:
        target_mod = module or "Outline"
        if target_mod not in by_name:
            print(f"[spec-run:FAIL] unknown module: {target_mod}")
            return 1
        main_fn = by_name[target_mod].functions.get("main")
        if main_fn is not None and re.search(r"::\s*IO\s*\(\s*\)", main_fn.signature):
            main_src = "\n".join(
                [
                    "module SpecRunnerMain (specRunnerMain) where",
                    f"import qualified {target_mod} as TargetEntry",
                    "",
                    "specRunnerMain :: IO ()",
                    "specRunnerMain = TargetEntry.main",
                    "",
                ]
            )
        elif "specExamples" not in by_name[target_mod].functions:
            print(f"[spec-run] {target_mod} does not define `main :: IO ()` or `specExamples :: [(String, String)]`.")
            print('Usage: python3 scripts/spec_tool.py run "<pure Haskell expression>" [--module <Mod>]')
            return 0
        else:
            main_src = "\n".join(
                [
                    "{-# LANGUAGE TypeApplications #-}",
                    "module SpecRunnerMain (specRunnerMain) where",
                    f"import {target_mod} (specExamples)",
                    *_runner_helpers_hs(),
                    "",
                    "specRunnerMain :: IO ()",
                    "specRunnerMain = do",
                    "  tags <- mapM (uncurry evalCase) specExamples",
                    '  let evalCnt = length (filter (== "EVAL") tags)',
                    '      leafCnt = length (filter (== "LEAF") tags)',
                    '      errCnt = length (filter (== "ERROR") tags)',
                    "  if errCnt > 0",
                    "    then do",
                    '      putStrLn ("[spec-run:FAIL] evaluated=" <> show evalCnt <> " leaves=" <> show leafCnt <> " errors=" <> show errCnt)',
                    "      exitFailure",
                    '    else putStrLn ("[spec-run:PASS] evaluated=" <> show evalCnt <> " leaves=" <> show leafCnt)',
                    "",
                ]
            )

    with tempfile.TemporaryDirectory(prefix="ubx_spec_run_") as run_tmp:
        bin_path = pathlib.Path(run_tmp) / "spec_runner"
        ok, _, _, detail = _compile_and_link_runner(root, spec_dir, main_src, out_bin=bin_path)
        if not ok:
            print("[spec-run:FAIL]")
            for line in detail.splitlines():
                print("  " + line)
            return 1
        proc = subprocess.run([str(bin_path)], cwd=str(root), capture_output=True, text=True, check=False)
        if proc.stdout:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        return proc.returncode


def cmd_check(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    no_ghc: bool,
    max_loc: int = 0,
) -> int:
    if not spec_dir.is_dir():
        print(f"[spec-check:FAIL] missing directory: {spec_dir}")
        return 1
    files = sorted(spec_dir.rglob("*.hs"))
    hits: List[str] = []
    for fp in files:
        hits.extend(audit_spec_file(root, fp, max_loc=max_loc))
    if not no_ghc:
        hits.extend(run_ghc_check(root, spec_dir, files))
    if hits:
        print("[spec-check:FAIL]")
        for h in hits:
            print("  " + h)
        return 1
    mode = "static-only" if no_ghc else "ghc -fno-code"
    print(f"[spec-check:PASS] files={len(files)} mode={mode} violations=0")
    return 0


def _render_fn_tree(
    fn_name: str,
    local_mod: SpecModule,
    global_fns: Dict[str, Tuple[SpecModule, DeclSpec]],
    indent: int,
    stack: Set[str],
    lines: List[str],
    expand_imports: bool = False,
) -> None:
    prefix = "  " * indent
    if fn_name in local_mod.functions:
        mod, fn = local_mod, local_mod.functions[fn_name]
        qual = fn_name
        is_external = False
    elif fn_name in global_fns:
        mod, fn = global_fns[fn_name]
        qual = f"{mod.module_name}.{fn_name}"
        is_external = True
    else:
        return

    is_entry = (not is_external) and fn_name == ENTRY_FN_NAME
    if fn.status == "LEAF":
        if is_external:
            tag = f"REF -> LEAF: \"{fn.leaf_intent}\""
        elif is_entry:
            tag = f"ENTRY / LEAF: \"{fn.leaf_intent}\""
        else:
            tag = f"LEAF: \"{fn.leaf_intent}\""
        lines.append(f"{prefix}- {qual} [{tag}]")
        return

    if is_external and not expand_imports:
        lines.append(f"{prefix}- {qual} [REF -> EXPANDED]")
        return

    if fn_name in stack:
        lines.append(f"{prefix}- {qual} [CYCLE]")
        return

    label = "ENTRY / EXPANDED" if is_entry else "EXPANDED"
    lines.append(f"{prefix}- {qual} [{label}]")
    for il in fn.inline_leaves:
        lines.append(f"{prefix}  * [INLINE LEAF: \"{il}\"]")
    next_stack = stack | {fn_name}
    for callee in fn.calls:
        _render_fn_tree(callee, mod, global_fns, indent + 1, next_stack, lines, expand_imports=expand_imports)


def _matches_file_filter(
    mod: SpecModule,
    file_filter: Optional[str],
    spec_dir_rel: str = "",
) -> bool:
    if not file_filter:
        return True
    norm_filter = file_filter.replace("\\", "/").strip()
    norm_rel = mod.rel_path.replace("\\", "/")
    if norm_filter in (mod.module_name, norm_rel, pathlib.Path(norm_rel).name):
        return True
    if mod.module_name.startswith(f"{norm_filter}."):
        return True
    dir_prefix = norm_filter.rstrip("/")
    if dir_prefix:
        if norm_rel.startswith(f"{dir_prefix}/"):
            return True
        if spec_dir_rel:
            base = spec_dir_rel.replace("\\", "/").strip("/")
            rel_under = norm_rel[len(base) + 1 :] if norm_rel.startswith(f"{base}/") else norm_rel
            if rel_under.startswith(f"{dir_prefix}/"):
                return True
    return False


def build_outline_data(
    modules: Sequence[SpecModule],
    file_filter: Optional[str],
    expand_imports: bool = False,
    spec_dir_rel: str = "",
) -> Dict[str, object]:
    global_fns: Dict[str, Tuple[SpecModule, DeclSpec]] = {}
    for m in modules:
        for fname, fn in m.functions.items():
            if fname in NON_OUTLINE_FNS:
                continue
            global_fns.setdefault(fname, (m, fn))

    selected = []
    for m in modules:
        if m.module_name == "SpecPrelude":
            continue
        if not _matches_file_filter(m, file_filter, spec_dir_rel=spec_dir_rel):
            continue
        selected.append(m)

    selected.sort(
        key=lambda m: (
            0 if m.module_name == ENTRY_MODULE_NAME else (1 if ENTRY_FN_NAME in m.functions else 2),
            m.module_name,
        )
    )

    out_mods = []
    for m in selected:
        outline_fns = {k: v for k, v in m.functions.items() if k not in NON_OUTLINE_FNS}
        called_locally: Set[str] = set()
        for fn in outline_fns.values():
            for c in fn.calls:
                if c in outline_fns:
                    called_locally.add(c)
        roots = [
            name
            for kind, name in m.decl_order
            if kind == "fn" and name in outline_fns and name not in called_locally
        ]
        if not roots:
            roots = list(outline_fns.keys())
        if ENTRY_FN_NAME in roots:
            roots = [ENTRY_FN_NAME] + [r for r in roots if r != ENTRY_FN_NAME]

        tree_lines: List[str] = []
        for r in roots:
            _render_fn_tree(r, m, global_fns, 1, set(), tree_lines, expand_imports=expand_imports)

        exp_cnt = sum(1 for f in outline_fns.values() if f.status == "EXPANDED")
        leaf_cnt = sum(1 for f in outline_fns.values() if f.status == "LEAF")
        inline_cnt = sum(len(f.inline_leaves) for f in outline_fns.values())
        out_mods.append(
            {
                "module": m.module_name,
                "path": m.rel_path,
                "domain": m.domain,
                "entry": ENTRY_FN_NAME if ENTRY_FN_NAME in outline_fns else None,
                "loc": m.loc,
                "targets": m.targets,
                "types": list(m.types.keys()),
                "expanded": exp_cnt,
                "leaves": leaf_cnt,
                "inline_leaves": inline_cnt,
                "tree": tree_lines,
            }
        )
    return {"modules": out_mods}


def _wrap_csv_block(
    first_prefix: str,
    cont_prefix: str,
    items: Sequence[str],
    width: int = 100,
) -> List[str]:
    if not items:
        return [first_prefix.rstrip()]
    lines: List[str] = []
    current = first_prefix
    line_has_item = False
    for idx, item in enumerate(items):
        suffix = "," if idx + 1 < len(items) else ""
        token = f"{item}{suffix}"
        if line_has_item and len(current) + 1 + len(token) > width:
            lines.append(current)
            current = f"{cont_prefix}{token}"
        elif line_has_item:
            current = f"{current} {token}"
        else:
            current = f"{current}{token}"
            line_has_item = True
    lines.append(current)
    return lines


def _parse_indented_tree(lines: Sequence[str]) -> List[Tuple[str, List[Tuple[str, list]]]]:
    roots: List[Tuple[str, List]] = []
    stack: List[Tuple[int, List]] = []
    item_re = re.compile(r"^(\s*)[-*]\s+(.*)$")
    for line in lines:
        m = item_re.match(line)
        if not m:
            continue
        indent = len(m.group(1))
        text = m.group(2)
        children: List = []
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if stack:
            stack[-1][1].append((text, children))
        else:
            roots.append((text, children))
        stack.append((indent, children))
    return roots


def _render_box_nodes(
    nodes: Sequence[Tuple[str, List]],
    prefix: str,
    out: List[str],
    has_more_siblings: bool = False,
) -> None:
    for idx, (text, children) in enumerate(nodes):
        is_last = (idx == len(nodes) - 1) and not has_more_siblings
        conn = "└── " if is_last else "├── "
        child_prefix = prefix + ("    " if is_last else "│   ")
        out.append(f"{prefix}{conn}{text}")
        if children:
            _render_box_nodes(children, child_prefix, out)


def _build_dir_tree(
    items: Sequence[Dict[str, object]],
    spec_dir_rel: str,
) -> Dict[str, object]:
    root_node: Dict[str, object] = {"dirs": {}, "files": []}
    base = spec_dir_rel.replace("\\", "/").strip("/")
    for item in items:
        rel = str(item.get("path", "")).replace("\\", "/")
        sub: Optional[str] = None
        if base and rel.startswith(f"{base}/"):
            sub = rel[len(base) + 1 :]
        if sub is not None:
            dir_parts = sub.split("/")[:-1]
        else:
            dir_parts = str(item.get("module", "")).split(".")[:-1]
        cur = root_node
        for part in dir_parts:
            dirs: Dict[str, Dict[str, object]] = cur["dirs"]  # type: ignore[assignment]
            cur = dirs.setdefault(part, {"dirs": {}, "files": []})
        files: List[Dict[str, object]] = cur["files"]  # type: ignore[assignment]
        files.append(item)
    return root_node


def _count_dir_mods(node: Dict[str, object]) -> int:
    files: List[Dict[str, object]] = node["files"]  # type: ignore[assignment]
    dirs: Dict[str, Dict[str, object]] = node["dirs"]  # type: ignore[assignment]
    return len(files) + sum(_count_dir_mods(child) for child in dirs.values())


def _sorted_dir_entries(node: Dict[str, object]) -> List[Tuple[str, object]]:
    files: List[Dict[str, object]] = node["files"]  # type: ignore[assignment]
    dirs: Dict[str, Dict[str, object]] = node["dirs"]  # type: ignore[assignment]
    sorted_files = sorted(
        files,
        key=lambda m: (
            0 if m.get("module") == ENTRY_MODULE_NAME else (1 if m.get("entry") == ENTRY_FN_NAME else 2),
            pathlib.Path(str(m.get("path", ""))).name,
        ),
    )
    entries: List[Tuple[str, object]] = [("file", m) for m in sorted_files]
    for dname in sorted(dirs.keys()):
        entries.append(("dir", (dname, dirs[dname])))
    return entries


def _collect_source_call_graphs(
    root: pathlib.Path,
    selected: Sequence[SpecModule],
) -> Dict[str, List[Dict[str, object]]]:
    try:
        mod_to_src, _ = _build_source_spec_map(root, scope="all")
    except Exception:
        mod_to_src = {}

    def _resolved_targets(m: SpecModule) -> List[str]:
        if m.targets:
            return [t.replace("\\", "/") for t in m.targets]
        mapped = mod_to_src.get(m.module_name)
        if mapped is not None:
            try:
                return [mapped.relative_to(root).as_posix()]
            except ValueError:
                return []
        return []

    target_paths = [
        (root / t).resolve()
        for m in selected
        for t in _resolved_targets(m)
        if (root / t).is_file()
    ]
    if not target_paths:
        return {}
    by_file, fn_map = _cg_build_graph(root, target_paths)
    graphs: Dict[str, List[Dict[str, object]]] = {}
    for m in selected:
        entries: List[Dict[str, object]] = []
        for rel in _resolved_targets(m):
            entries.append({"target": rel, "tree": _cg_render_file_tree(rel, by_file, fn_map)})
        if entries:
            graphs[m.module_name] = entries
    return graphs


def _format_module_header(
    m: Dict[str, object],
    prefix: str,
    conn: str,
    child_prefix: str,
) -> List[str]:
    fname = pathlib.Path(str(m.get("path", ""))).name
    header = f"{fname} ({m.get('loc', 0)} LOC)"
    if m.get("entry"):
        header += f" [entry: {m['entry']}]"
    if m.get("domain"):
        header += f" [domain: {m['domain']}]"
    types: List[str] = list(m.get("types", []))  # type: ignore[arg-type]
    if types:
        first_p = f"{prefix}{conn}{header} ── "
        cont_p = f"{child_prefix}{' ' * (len(header) + 4)}"
        return _wrap_csv_block(first_p, cont_p, types)
    return [f"{prefix}{conn}{header}"]


def format_outline_tree(
    data: Dict[str, object],
    spec_dir_label: str,
    call_graphs: Optional[Dict[str, List[Dict[str, object]]]] = None,
) -> List[str]:
    items: List[Dict[str, object]] = list(data.get("modules", []))  # type: ignore[arg-type]
    total_mods = len(items)
    total_loc = sum(int(m.get("loc", 0)) for m in items)
    mod_word = "module" if total_mods == 1 else "modules"
    out = [f"{spec_dir_label.rstrip('/')}/ ({total_mods} {mod_word}, {total_loc:,} LOC)"]
    if not items:
        return out

    tree = _build_dir_tree(items, spec_dir_label)

    def _emit_node(node: Dict[str, object], prefix: str, depth: int) -> None:
        entries = _sorted_dir_entries(node)
        for idx, (kind, payload) in enumerate(entries):
            is_last = idx == len(entries) - 1
            conn = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            if kind == "dir":
                dname, dnode = payload  # type: ignore[misc]
                cnt = _count_dir_mods(dnode)
                mw = "module" if cnt == 1 else "modules"
                out.append(f"{prefix}{conn}{dname}/ ({cnt} {mw})")
                _emit_node(dnode, child_prefix, depth + 1)
                if depth == 0 and not is_last:
                    out.append(f"{prefix}│")
                continue

            m: Dict[str, object] = payload  # type: ignore[assignment]
            out.extend(_format_module_header(m, prefix, conn, child_prefix))

            parsed = _parse_indented_tree(m.get("tree", []))  # type: ignore[arg-type]
            cg_entries = (call_graphs or {}).get(str(m.get("module", "")), [])
            sections: List[Tuple[str, List[Tuple[str, List]]]] = []
            if parsed or not cg_entries:
                sec_lbl = (
                    f"spec: (expanded={m.get('expanded', 0)} "
                    f"leaf={m.get('leaves', 0)} "
                    f"inline_leaf={m.get('inline_leaves', 0)})"
                )
                sections.append((sec_lbl, parsed))
            for cg in cg_entries:
                cg_tree = _parse_indented_tree(cg.get("tree", []))  # type: ignore[arg-type]
                sections.append((f"calls: {cg['target']}", cg_tree))

            for si, (sec_lbl, sec_nodes) in enumerate(sections):
                s_last = si == len(sections) - 1
                s_conn = "└── " if s_last else "├── "
                s_child = child_prefix + ("    " if s_last else "│   ")
                out.append(f"{child_prefix}{s_conn}{sec_lbl}")
                if sec_nodes:
                    _render_box_nodes(sec_nodes, s_child, out)

            if depth == 0 and not is_last and entries[idx + 1][0] == "dir":
                out.append(f"{prefix}│")

    _emit_node(tree, "", 0)
    return out


def format_summary_tree(
    data: Dict[str, object],
    spec_dir_label: str,
) -> List[str]:
    items: List[Dict[str, object]] = list(data.get("modules", []))  # type: ignore[arg-type]
    total_mods = len(items)
    total_loc = sum(int(m.get("loc", 0)) for m in items)
    mod_word = "module" if total_mods == 1 else "modules"
    out = [f"{spec_dir_label.rstrip('/')}/ ({total_mods} {mod_word}, {total_loc:,} LOC)"]
    if not items:
        return out

    tree = _build_dir_tree(items, spec_dir_label)

    def _emit_node(node: Dict[str, object], prefix: str, depth: int) -> None:
        entries = _sorted_dir_entries(node)
        for idx, (kind, payload) in enumerate(entries):
            is_last = idx == len(entries) - 1
            conn = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            if kind == "dir":
                dname, dnode = payload  # type: ignore[misc]
                cnt = _count_dir_mods(dnode)
                mw = "module" if cnt == 1 else "modules"
                out.append(f"{prefix}{conn}{dname}/ ({cnt} {mw})")
                _emit_node(dnode, child_prefix, depth + 1)
                if depth == 0 and not is_last:
                    out.append(f"{prefix}│")
                continue

            m: Dict[str, object] = payload  # type: ignore[assignment]
            out.extend(_format_module_header(m, prefix, conn, child_prefix))

            parsed = _parse_indented_tree(m.get("tree", []))  # type: ignore[arg-type]
            expanded_nodes: List[Tuple[str, List]] = []
            flat_leaf_names: List[str] = []
            for text, children in parsed:
                is_special = (
                    bool(children)
                    or "[ENTRY" in text
                    or "[EXPANDED]" in text
                    or "[REF" in text
                    or "[CYCLE]" in text
                )
                if is_special:
                    expanded_nodes.append((text, children))
                else:
                    flat_leaf_names.append(text.split(" [", 1)[0])
            if expanded_nodes:
                _render_box_nodes(
                    expanded_nodes,
                    child_prefix,
                    out,
                    has_more_siblings=bool(flat_leaf_names),
                )
            if flat_leaf_names:
                label = "fns: " if not expanded_nodes else "leaves: "
                out.extend(
                    _wrap_csv_block(
                        f"{child_prefix}└── {label}",
                        f"{child_prefix}    {' ' * len(label)}",
                        flat_leaf_names,
                    )
                )
            if depth == 0 and not is_last and entries[idx + 1][0] == "dir":
                out.append(f"{prefix}│")

    _emit_node(tree, "", 0)
    return out


def format_verbose_outline_tree(
    out_mods: Sequence[Dict[str, object]],
    spec_dir_label: str,
) -> List[str]:
    total_mods = len(out_mods)
    mod_word = "module" if total_mods == 1 else "modules"
    out = [f"{spec_dir_label.rstrip('/')}/ ({total_mods} {mod_word}, verbose call graph)"]
    if not out_mods:
        return out

    tree = _build_dir_tree(out_mods, spec_dir_label)

    def _emit_node(node: Dict[str, object], prefix: str, depth: int) -> None:
        entries = _sorted_dir_entries(node)
        for idx, (kind, payload) in enumerate(entries):
            is_last = idx == len(entries) - 1
            conn = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            if kind == "dir":
                dname, dnode = payload  # type: ignore[misc]
                cnt = _count_dir_mods(dnode)
                mw = "module" if cnt == 1 else "modules"
                out.append(f"{prefix}{conn}{dname}/ ({cnt} {mw})")
                _emit_node(dnode, child_prefix, depth + 1)
                if depth == 0 and not is_last:
                    out.append(f"{prefix}│")
                continue

            m: Dict[str, object] = payload  # type: ignore[assignment]
            fname = pathlib.Path(str(m.get("path", ""))).name
            targets: List[Dict[str, object]] = list(m.get("targets", []))  # type: ignore[arg-type]
            if len(targets) == 1:
                entry = targets[0]
                out.append(f"{prefix}{conn}{fname} → {entry['target']}")
                _render_box_nodes(_parse_indented_tree(entry["tree"]), child_prefix, out)  # type: ignore[arg-type]
            elif len(targets) > 1:
                out.append(f"{prefix}{conn}{fname}")
                for ti, entry in enumerate(targets):
                    t_last = ti == len(targets) - 1
                    t_conn = "└── " if t_last else "├── "
                    t_child = child_prefix + ("    " if t_last else "│   ")
                    out.append(f"{child_prefix}{t_conn}@target: {entry['target']}")
                    _render_box_nodes(_parse_indented_tree(entry["tree"]), t_child, out)  # type: ignore[arg-type]
            else:
                out.append(f"{prefix}{conn}{fname} (no @target)")
            if depth == 0 and not is_last and entries[idx + 1][0] == "dir":
                out.append(f"{prefix}│")

    _emit_node(tree, "", 0)
    return out


def cmd_outline(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    file_filter: Optional[str],
    as_json: bool,
    expand_imports: bool = False,
    verbose: bool = False,
) -> int:
    mods = load_spec_modules(root, spec_dir)
    try:
        spec_dir_label = spec_dir.relative_to(root).as_posix()
    except ValueError:
        spec_dir_label = spec_dir.name
    selected = [
        m
        for m in mods
        if m.module_name != "SpecPrelude"
        and _matches_file_filter(m, file_filter, spec_dir_rel=spec_dir_label)
    ]
    selected.sort(
        key=lambda m: (
            0 if m.module_name == ENTRY_MODULE_NAME else (1 if ENTRY_FN_NAME in m.functions else 2),
            m.module_name,
        )
    )
    if verbose and as_json:
        call_graphs = _collect_source_call_graphs(root, selected)
        out_mods = [
            {
                "module": m.module_name,
                "path": m.rel_path,
                "targets": call_graphs.get(m.module_name, []),
            }
            for m in selected
        ]
        print(json.dumps({"verbose": True, "modules": out_mods}, indent=2, ensure_ascii=False))
        return 0
    data = build_outline_data(
        mods,
        file_filter,
        expand_imports=expand_imports,
        spec_dir_rel=spec_dir_label,
    )
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    call_graphs = _collect_source_call_graphs(root, selected)
    print("\n".join(format_outline_tree(data, spec_dir_label, call_graphs=call_graphs)))
    return 0


def cmd_summary(
    root: pathlib.Path,
    spec_dir: pathlib.Path,
    file_filter: Optional[str],
    as_json: bool,
) -> int:
    mods = load_spec_modules(root, spec_dir)
    try:
        spec_dir_label = spec_dir.relative_to(root).as_posix()
    except ValueError:
        spec_dir_label = spec_dir.name
    data = build_outline_data(
        mods,
        file_filter,
        expand_imports=False,
        spec_dir_rel=spec_dir_label,
    )
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    print("\n".join(format_summary_tree(data, spec_dir_label)))
    return 0


def _git_stdout(root: pathlib.Path, args: Sequence[str]) -> Tuple[int, str]:
    proc = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout


def _compare_modules(before: Optional[SpecModule], after: Optional[SpecModule]) -> List[Dict[str, object]]:
    events: List[Dict[str, object]] = []
    if before is None and after is not None:
        for tname in after.types:
            events.append({"change": "TYPE_ADDED", "name": tname})
        for fname, fn in after.functions.items():
            events.append({"change": f"FN_ADDED [{fn.status}]", "name": fname, "intent": fn.leaf_intent})
        return events
    if before is not None and after is None:
        for tname in before.types:
            events.append({"change": "TYPE_REMOVED", "name": tname})
        for fname in before.functions:
            events.append({"change": "FN_REMOVED", "name": fname})
        return events
    assert before is not None and after is not None

    for tname, tdecl in after.types.items():
        if tname not in before.types:
            events.append({"change": "TYPE_ADDED", "name": tname})
        elif before.types[tname].raw_text != tdecl.raw_text:
            events.append({"change": "TYPE_MODIFIED", "name": tname})
    for tname in before.types:
        if tname not in after.types:
            events.append({"change": "TYPE_REMOVED", "name": tname})

    for fname, afn in after.functions.items():
        if fname not in before.functions:
            events.append({"change": f"FN_ADDED [{afn.status}]", "name": fname, "intent": afn.leaf_intent})
            continue
        bfn = before.functions[fname]
        if bfn.raw_text == afn.raw_text:
            continue
        if bfn.status == "LEAF" and afn.status == "EXPANDED":
            chg = "FN_DRILLED_DOWN (LEAF -> EXPANDED)"
        elif bfn.status == "EXPANDED" and afn.status == "LEAF":
            chg = "FN_COLLAPSED (EXPANDED -> LEAF)"
        else:
            chg = f"FN_MODIFIED [{afn.status}]"
        events.append({"change": chg, "name": fname, "intent": afn.leaf_intent})
    for fname in before.functions:
        if fname not in after.functions:
            events.append({"change": "FN_REMOVED", "name": fname})
    return events


def compute_spec_diff(
    root: pathlib.Path, spec_dir: pathlib.Path, base: str, staged: bool
) -> Dict[str, object]:
    spec_rel = str(spec_dir.relative_to(root)).replace("\\", "/")
    rc_base, _ = _git_stdout(root, ["rev-parse", "--verify", base])
    has_base = rc_base == 0

    changed_paths: Set[str] = set()
    if staged:
        _, out = _git_stdout(root, ["diff", "--cached", "--name-only", "--", spec_rel])
        changed_paths.update(p.strip() for p in out.splitlines() if p.strip().endswith(".hs"))
    else:
        if has_base:
            _, out = _git_stdout(root, ["diff", base, "--name-only", "--", spec_rel])
            changed_paths.update(p.strip() for p in out.splitlines() if p.strip().endswith(".hs"))
        _, st_out = _git_stdout(root, ["status", "--porcelain", "-uall", "--", spec_rel])
        for line in st_out.splitlines():
            if len(line) >= 4:
                p = line[3:].strip().strip('"')
                if " -> " in p:
                    p = p.split(" -> ", 1)[1].strip('"')
                if p.endswith(".hs"):
                    changed_paths.add(p)

    all_spec_files = sorted(
        str(fp.relative_to(root)).replace("\\", "/") for fp in spec_dir.rglob("*.hs")
    )
    untouched = [p for p in all_spec_files if p not in changed_paths and pathlib.Path(p).name != PRELUDE_NAME]

    mod_to_src, spec_rel_to_src_rel = _build_source_spec_map(root, scope="all")
    changed_entries: List[Dict[str, object]] = []
    affected_targets: Set[str] = set()
    for rel in sorted(changed_paths):
        before_text: Optional[str] = None
        if has_base:
            rc, content = _git_stdout(root, ["show", f"{base}:{rel}"])
            if rc == 0:
                before_text = content
        after_text: Optional[str] = None
        if staged:
            rc, content = _git_stdout(root, ["show", f":{rel}"])
            if rc == 0:
                after_text = content
        else:
            fp = root / rel
            if fp.is_file():
                after_text = fp.read_text(encoding="utf-8")

        before_mod = parse_spec_text(rel, before_text) if before_text is not None else None
        after_mod = parse_spec_text(rel, after_text) if after_text is not None else None
        events = _compare_modules(before_mod, after_mod)
        mod_ref = after_mod or before_mod
        targets = list(mod_ref.targets) if mod_ref and mod_ref.targets else []
        if not targets:
            inferred = spec_rel_to_src_rel.get(rel)
            if not inferred and mod_ref and mod_ref.module_name in mod_to_src:
                inferred = mod_to_src[mod_ref.module_name].relative_to(root).as_posix()
            if inferred:
                targets = [inferred]
        anchors = [asdict(a) for a in (mod_ref.anchors if mod_ref else [])]
        affected_targets.update(targets)

        hunk_lines = list(
            difflib.unified_diff(
                (before_text or "").splitlines(),
                (after_text or "").splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        changed_entries.append(
            {
                "path": rel,
                "module": (after_mod or before_mod).module_name if (after_mod or before_mod) else rel,
                "targets": targets,
                "anchors": anchors,
                "events": events,
                "hunks": hunk_lines,
            }
        )

    return {
        "base": base if has_base else None,
        "staged": staged,
        "changed": changed_entries,
        "affected_targets": sorted(affected_targets),
        "untouched_modules": untouched,
    }


def cmd_diff(root: pathlib.Path, spec_dir: pathlib.Path, base: str, staged: bool, as_json: bool) -> int:
    data = compute_spec_diff(root, spec_dir, base, staged)
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    changed = data["changed"]
    if not changed:
        print(f"[spec-diff] No changes detected under {spec_dir.name}/.")
        print(f"  untouched: {', '.join(data['untouched_modules']) or '(none)'}")
        return 0
    print(f"[spec-diff] base={data['base'] or '(unborn)'} staged={data['staged']}")
    for entry in changed:  # type: ignore[union-attr]
        print(f"\n=== {entry['module']} ({entry['path']}) ===")
        print(f"  @target: {', '.join(entry['targets']) or '(none)'}")
        for ev in entry["events"]:
            extra = f" — \"{ev['intent']}\"" if ev.get("intent") else ""
            print(f"  * {ev['change']}: {ev['name']}{extra}")
        if entry["hunks"]:
            print("  --- diff ---")
            for hl in entry["hunks"][:80]:
                print("  " + hl)
            if len(entry["hunks"]) > 80:
                print(f"  ... ({len(entry['hunks']) - 80} more lines)")
    print(f"\nAffected @target files ({len(data['affected_targets'])}): {', '.join(data['affected_targets']) or '(none)'}")
    print(f"Untouched spec modules (skip full audit): {', '.join(data['untouched_modules']) or '(none)'}")
    return 0


def check_anchors_data(root: pathlib.Path, spec_dir: pathlib.Path) -> Tuple[List[str], List[str]]:
    mods = load_spec_modules(root, spec_dir)
    ok_lines: List[str] = []
    warn_lines: List[str] = []
    for mod in mods:
        for anch in mod.anchors:
            tgt = root / anch.path
            if not tgt.is_file():
                warn_lines.append(f"[DRIFT-WARN] {mod.rel_path}: missing anchor file `{anch.path}`")
                continue
            body = tgt.read_text(encoding="utf-8")
            for sym in anch.symbols:
                if re.search(rf"\b{re.escape(sym)}\b", body):
                    ok_lines.append(f"[OK] {mod.rel_path}: {anch.path} :: {sym}")
                else:
                    warn_lines.append(f"[DRIFT-WARN] {mod.rel_path}: missing symbol `{sym}` in `{anch.path}`")
        if mod.module_name == "SpecPrelude":
            continue
        target_bodies: List[str] = []
        if mod.sync_mode == "declarative" or mod.derivation_exports:
            for tpath in mod.targets:
                tgt = root / tpath
                if tgt.is_file():
                    ok_lines.append(f"[OK] {mod.rel_path}: TargetFile `{tpath}`")
                    target_bodies.append(tgt.read_text(encoding="utf-8"))
                else:
                    warn_lines.append(f"[DRIFT-WARN] {mod.rel_path}: missing TargetFile `{tpath}`")
        for apath in mod.derivation_assets:
            atgt = root / apath
            if atgt.is_file():
                ok_lines.append(f"[OK] {mod.rel_path}: AssetFile `{apath}`")
            else:
                warn_lines.append(f"[DRIFT-WARN] {mod.rel_path}: missing AssetFile `{apath}`")
        for sym in mod.derivation_exports:
            if any(re.search(rf"\b{re.escape(sym)}\b", body) for body in target_bodies):
                ok_lines.append(f"[OK] {mod.rel_path}: deliverable symbol `{sym}`")
            else:
                warn_lines.append(f"[DRIFT-WARN] {mod.rel_path}: missing deliverable symbol `{sym}`")
    return ok_lines, warn_lines


def cmd_check_anchors(root: pathlib.Path, spec_dir: pathlib.Path, strict: bool) -> int:
    ok_lines, warn_lines = check_anchors_data(root, spec_dir)
    for line in ok_lines:
        print(line)
    for line in warn_lines:
        print(line)
    status = "FAIL" if (strict and warn_lines) else "PASS"
    print(f"[spec-anchors:{status}] ok={len(ok_lines)} warnings={len(warn_lines)} strict={strict}")
    return 1 if (strict and warn_lines) else 0


def run_self_test() -> int:
    failures: List[str] = []
    with tempfile.TemporaryDirectory(prefix="spec_tool_selftest_") as td:
        root = pathlib.Path(td)
        specs = root / DEFAULT_SPEC_DIR
        specs.mkdir(parents=True)
        (root / "src").mkdir()
        (root / "src" / "demo.rs").write_text("pub fn alpha() {}\npub struct State {}\n", encoding="utf-8")
        (root / "src" / "Demo.hs").write_text("module Demo where\nbeta :: Int\nbeta = 1\n", encoding="utf-8")

        prelude_src = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "module SpecPrelude (leaf, leafOn, (|>)) where\n"
            "leaf :: String -> a\n"
            'leaf m = error ("SPEC_LEAF: " <> m)\n'
            "leafOn :: d -> String -> a\n"
            'leafOn !_d m = error ("SPEC_LEAF: " <> m)\n'
            "infixl 1 |>\n"
            "(|>) :: a -> (a -> b) -> b\n"
            "x |> f = f x\n"
        )
        (specs / "SpecPrelude.hs").write_text(prelude_src, encoding="utf-8")

        valid_v1 = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "{-# LANGUAGE OverloadedRecordDot #-}\n"
            "-- @spec-domain: demo\n"
            "-- @target: src/demo.rs\n"
            "-- @anchor: src/demo.rs :: alpha, State\n"
            "-- @anchor: src/Demo.hs :: beta\n"
            "module DemoSpec (Phase (..), runDemo) where\n"
            "import SpecPrelude (leafOn, (|>))\n"
            "data Phase = Init | Done deriving (Eq, Show)\n"
            "runDemo ::\n"
            "  Phase ->\n"
            "  Phase\n"
            "runDemo p =\n"
            "  p |> stepOne |> stepTwo\n"
            "stepOne :: Phase -> Phase\n"
            'stepOne p = leafOn p "First step"\n'
            "stepTwo :: Phase -> Phase\n"
            "stepTwo p = case p of\n"
            '  Init -> leafOn p "Handle init"\n'
            "  Done -> Done\n"
        )
        demo_spec = specs / "DemoSpec.hs"
        demo_spec.write_text(valid_v1, encoding="utf-8")

        # 1. check passes with real ghc -fno-code and 0 leaks.
        if cmd_check(root, specs, no_ghc=False) != 0:
            failures.append("Expected valid DemoSpec to pass `check`")

        # 2. outline classifies EXPANDED, LEAF, inline leaf, guard callees, and multiline signature.
        out = build_outline_data(load_spec_modules(root, specs), None)
        mod_out = out["modules"][0]  # type: ignore[index]
        if mod_out["expanded"] != 2 or mod_out["leaves"] != 1 or mod_out["inline_leaves"] != 1:
            failures.append(f"Unexpected outline counts: {mod_out}")

        # 2b. guard callee extraction + cross-module [REF] rendering.
        guard_src = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "-- @target: src/demo.rs\n"
            "module GuardSpec (entry) where\n"
            "import DemoSpec (runDemo, Phase (..))\n"
            "import SpecPrelude (leafOn)\n"
            "entry :: Phase -> Phase\n"
            "entry p\n"
            "  | guardPred p = runDemo p\n"
            "  | otherwise = p\n"
            "guardPred :: Phase -> Bool\n"
            'guardPred p = leafOn p "Check guard"\n'
        )
        (specs / "GuardSpec.hs").write_text(guard_src, encoding="utf-8")
        if cmd_check(root, specs, no_ghc=False) != 0:
            failures.append("Expected GuardSpec to pass `check`")
        g_out = build_outline_data(load_spec_modules(root, specs), "GuardSpec")
        g_tree = "\n".join(g_out["modules"][0]["tree"])  # type: ignore[index]
        if "guardPred [LEAF:" not in g_tree or "[REF -> EXPANDED]" not in g_tree:
            failures.append(f"Expected guardPred child and cross-module REF in outline, got:\n{g_tree}")
        if g_tree.count("- guardPred") != 1:
            failures.append(f"guardPred should appear only under entry, got:\n{g_tree}")

        # 4a. untracked file discovery via `git status -uall` before committing.
        subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(root), check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=str(root), check=True)
        untracked_diff = compute_spec_diff(root, specs, "HEAD", staged=False)
        untracked_paths = {e["path"] for e in untracked_diff["changed"]}  # type: ignore[index]
        if f"{DEFAULT_SPEC_DIR}/DemoSpec.hs" not in untracked_paths or f"{DEFAULT_SPEC_DIR}/GuardSpec.hs" not in untracked_paths:
            failures.append(f"Expected untracked {DEFAULT_SPEC_DIR}/*.hs via -uall, got {untracked_paths}")
        (specs / "GuardSpec.hs").unlink()

        # 3. check-anchors validates both .rs and .hs and detects missing symbols.
        ok_a, warn_a = check_anchors_data(root, specs)
        if len(ok_a) != 3 or len(warn_a) != 0:
            failures.append(f"Unexpected anchors result: ok={ok_a} warn={warn_a}")
        bad_anchor = specs / "DemoSpec.hs"
        bad_anchor.write_text(valid_v1.replace("beta", "missing_sym"), encoding="utf-8")
        _, warn_b = check_anchors_data(root, specs)
        if len(warn_b) != 1:
            failures.append(f"Expected 1 missing anchor warning, got {warn_b}")
        bad_anchor.write_text(valid_v1, encoding="utf-8")

        # 4b. diff detects FN_DRILLED_DOWN (LEAF -> EXPANDED) and isolates @target.
        subprocess.run(["git", "add", "."], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True)

        valid_v2 = valid_v1.replace(
            'stepOne p = leafOn p "First step"',
            'stepOne p = case p of\n  Init -> Done\n  Done -> Done',
        )
        demo_spec.write_text(valid_v2, encoding="utf-8")
        diff_res = compute_spec_diff(root, specs, "HEAD", staged=False)
        ev_map = {e["name"]: e["change"] for e in diff_res["changed"][0]["events"]}  # type: ignore[index]
        if ev_map.get("stepOne") != "FN_DRILLED_DOWN (LEAF -> EXPANDED)":
            failures.append(f"Expected FN_DRILLED_DOWN for stepOne, got {ev_map}")
        if diff_res["affected_targets"] != ["src/demo.rs"]:
            failures.append(f"Expected affected_targets=['src/demo.rs'], got {diff_res['affected_targets']}")

        # 5. relaxed guards: >200 LOC, extensions, System.IO, IO () are allowed;
        # ambiguous intent (undefined, error "TODO...", empty leaf, -fdefer-type-errors) still fails;
        # missing @target still passes `check`.
        flex_file = specs / "BadSpec.hs"
        flex_src = (
            "{-# LANGUAGE DataKinds #-}\n"
            "{-# LANGUAGE GADTs #-}\n"
            "{-# LANGUAGE GHC2021 #-}\n"
            "{-# LANGUAGE TypeFamilies #-}\n"
            "module BadSpec (Tag (..), Wrap (..), Elem, sideEffectSpec) where\n"
            "import System.IO (Handle)\n"
            "import SpecPrelude (leaf)\n"
            "data Tag = A | B\n"
            "data Wrap (t :: Tag) where\n"
            "  WrapA :: Int -> Wrap 'A\n"
            "  WrapB :: String -> Wrap 'B\n"
            "type family Elem a where\n"
            "  Elem [x] = x\n"
            "sideEffectSpec :: Handle -> IO ()\n"
            'sideEffectSpec _ = leaf "Flush state to handle"\n'
            + ("\n" * 205)
        )
        flex_file.write_text(flex_src, encoding="utf-8")
        flex_hits = audit_spec_file(root, flex_file)
        if flex_hits:
            failures.append(f"Expected 0 audit violations for >200 LOC/extensions/IO, got {flex_hits}")
        if cmd_check(root, specs, no_ghc=False) != 0:
            failures.append("Expected >200 LOC spec with GADTs/DataKinds/TypeFamilies/IO to PASS `check`")

        ambiguous_cases = [
            ("bare_undefined", "module BadSpec where\nf :: Int\nf = undefined\n"),
            ("error_todo", "module BadSpec where\nf :: Int\nf = error \"TODO implement\"\n"),
            ("empty_leaf", "module BadSpec where\nimport SpecPrelude (leaf)\nf :: Int\nf = leaf \"\"\n"),
            ("empty_leaf_on", "module BadSpec where\nimport SpecPrelude (leafOn)\nf :: Int -> Int\nf x = leafOn x \"   \"\n"),
            ("defer_type_errors", "{-# OPTIONS_GHC -fdefer-type-errors #-}\nmodule BadSpec where\n"),
        ]
        for label, body in ambiguous_cases:
            flex_file.write_text(body, encoding="utf-8")
            hits = audit_spec_file(root, flex_file)
            if not hits:
                failures.append(f"Expected audit violation for {label}, got 0")
        draft_src = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "module BadSpec where\n"
            "draftUnused :: Int -> Int\n"
            "draftUnused x = 1\n"
        )
        flex_file.write_text(draft_src, encoding="utf-8")
        if cmd_check(root, specs, no_ghc=False) != 0:
            failures.append("Expected minimal draft spec with omitted export list and unused helper/param to PASS `check`")
        flex_file.unlink()

        # 6. Outline.main validation + ordering + build + run (no Main.main collision).
        outline_missing_main = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "-- @target: src/demo.rs\n"
            "module Outline (specExamples) where\n"
            "specExamples :: [(String, String)]\n"
            "specExamples = []\n"
        )
        outline_path = specs / "Outline.hs"
        outline_path.write_text(outline_missing_main, encoding="utf-8")
        if not any("must declare a `main` entry function" in h for h in audit_spec_file(root, outline_path)):
            failures.append("Expected audit violation when Outline.hs omits `main`")

        outline_src = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "-- @target: src/demo.rs\n"
            "module Outline (main, leafDemo, specExamples) where\n"
            "import DemoSpec (Phase (..), runDemo)\n"
            "import SpecPrelude (leafOn)\n"
            "main :: Phase -> Phase\n"
            "main = runDemo\n"
            "leafDemo :: Phase -> Phase\n"
            'leafDemo p = leafOn p "Synthetic leaf"\n'
            "specExamples :: [(String, String)]\n"
            "specExamples =\n"
            '  [ ("done", show (main Done))\n'
            '  , ("leaf", show (leafDemo Init))\n'
            "  ]\n"
        )
        outline_path.write_text(outline_src, encoding="utf-8")
        full_outline = build_outline_data(load_spec_modules(root, specs), None)
        first_mod = full_outline["modules"][0]  # type: ignore[index]
        first_tree = "\n".join(first_mod["tree"])
        if first_mod["module"] != "Outline" or first_mod["entry"] != "main":
            failures.append(f"Expected Outline with entry=main first, got {first_mod}")
        if "- main [ENTRY / EXPANDED]" not in first_tree:
            failures.append(f"Expected `- main [ENTRY / EXPANDED]` in Outline tree, got:\n{first_tree}")
        if cmd_build(root, specs) != 0:
            failures.append("Expected `build` to pass on DemoSpec + Outline")
        if cmd_run(root, specs, expr="main Done") != 0:
            failures.append("Expected `run` inline `main Done` [EVAL] to pass")
        if cmd_run(root, specs, expr="Outline.main Done") != 0:
            failures.append("Expected `run` inline `Outline.main Done` [EVAL] to pass")
        if cmd_run(root, specs, expr="leafDemo Init") != 0:
            failures.append("Expected `run` inline [LEAF] to pass")
        if cmd_run(root, specs) != 0:
            failures.append("Expected `run` default Outline.specExamples to pass")

        # 7. extract bootstraps empty dir for both .rs and .hs and guards non-empty overwrite.
        ext_rs_dir = root / "tmp_ext_rs"
        if cmd_extract(root, ext_rs_dir, explicit_files=["src/demo.rs"], verify=True) != 0:
            failures.append("Expected `extract --verify` to pass on synthetic Rust source")
        if cmd_extract(root, ext_rs_dir, explicit_files=["src/demo.rs"], force=False) == 0:
            failures.append("Expected `extract` without --force to fail on non-empty dir")
        hs_demo = root / "src" / "DemoHs.hs"
        hs_demo.write_text(
            "module DemoHs where\n"
            "data Mode = A | B deriving (Eq, Show)\n"
            "stepMode :: Mode -> Mode\n"
            "stepMode x = helperMode x\n"
            "helperMode :: Mode -> Mode\n"
            "helperMode x = leafMode (leafMode x)\n"
            "leafMode :: Mode -> Mode\n"
            "leafMode x = x\n"
            "loopMode :: Mode -> Mode\n"
            "loopMode x = loopMode x\n",
            encoding="utf-8",
        )
        ext_hs_dir = root / "tmp_ext_hs"
        if cmd_extract(root, ext_hs_dir, explicit_files=["src/DemoHs.hs"], verify=True, verbose=True) != 0:
            failures.append("Expected `extract --verify --verbose` to pass on synthetic Haskell source")
        hs_vfile = ext_hs_dir / VERBOSE_OUTLINE_FILENAME
        if not hs_vfile.is_file():
            failures.append("Expected OUTLINE_VERBOSE.txt from Haskell `extract --verbose`")
        else:
            hs_vtxt = hs_vfile.read_text(encoding="utf-8")
            for tok in ("[ENTRY]", "[TERMINAL]", "[CYCLE]"):
                if tok not in hs_vtxt:
                    failures.append(f"Expected {tok} in Haskell OUTLINE_VERBOSE.txt, got:\n{hs_vtxt}")

        # 8. verbose call-stack outline for both Rust and Haskell.
        rs_cg = root / "src" / "cg_demo.rs"
        rs_cg.write_text(
            "pub fn entry() { helper(); helper(); }\n"
            "fn helper() { leaf_term(); }\n"
            "fn leaf_term() {}\n"
            "fn cycle_fn() { cycle_fn(); }\n",
            encoding="utf-8",
        )
        ext_rs_cg = root / "tmp_ext_rs_cg"
        if cmd_extract(root, ext_rs_cg, explicit_files=["src/cg_demo.rs"], verify=True, verbose=True) != 0:
            failures.append("Expected `extract --verify --verbose` to pass on synthetic Rust call graph")
        rs_vfile = ext_rs_cg / VERBOSE_OUTLINE_FILENAME
        if not rs_vfile.is_file():
            failures.append("Expected OUTLINE_VERBOSE.txt from Rust `extract --verbose`")
        else:
            rs_vtxt = rs_vfile.read_text(encoding="utf-8")
            for tok in ("[ENTRY]", "[TERMINAL]", "[CYCLE]"):
                if tok not in rs_vtxt:
                    failures.append(f"Expected {tok} in Rust OUTLINE_VERBOSE.txt, got:\n{rs_vtxt}")
        if cmd_outline(root, ext_hs_dir, file_filter=None, as_json=False, verbose=True) != 0:
            failures.append("Expected `outline --verbose` to succeed on Haskell specs")
        if cmd_outline(root, ext_rs_cg, file_filter=None, as_json=False, verbose=True) != 0:
            failures.append("Expected `outline --verbose` to succeed on Rust specs")

        # 9. resolve performs zoom-preserving Code -> Spec drift sync idempotently.
        res_root = root / "res_proj"
        gh_src = res_root / "crates" / "gh_domain" / "src"
        gh_src.mkdir(parents=True)
        (gh_src / "alpha.rs").write_text(
            "pub fn keep_me() {}\npub fn gone_fn() {}\n",
            encoding="utf-8",
        )
        (gh_src / "orphan.rs").write_text("pub fn orphan_fn() {}\n", encoding="utf-8")
        res_specs = res_root / DEFAULT_SPEC_DIR
        if cmd_extract(res_root, res_specs, scope="domain", verbose=True, verify=True) != 0:
            failures.append("Expected bootstrap extract for resolve self-test to pass")
        alpha_spec = res_specs / "GhDomain" / "Alpha.hs"
        alpha_custom = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "-- @anchor: crates/gh_domain/src/alpha.rs :: keep_me, gone_fn\n"
            "module GhDomain.Alpha (customExpanded) where\n"
            "import SpecPrelude (leafOn)\n"
            "customExpanded :: Int -> Int\n"
            "customExpanded x = leafOn x \"Custom keep note\"\n"
        )
        alpha_spec.write_text(alpha_custom, encoding="utf-8")
        # Hand-written conceptual spec with no @target and no matching source file must be preserved.
        design_note = res_specs / "DesignNote.hs"
        design_note.write_text(
            "{-# LANGUAGE GHC2021 #-}\n"
            "module DesignNote (idea) where\n"
            "idea :: Int -> Int\n"
            "idea x = x + 1\n",
            encoding="utf-8",
        )
        (gh_src / "alpha.rs").write_text(
            "pub fn keep_me() {}\npub fn fresh_fn() {}\n",
            encoding="utf-8",
        )
        (gh_src / "orphan.rs").unlink()
        (gh_src / "beta.rs").write_text(
            "pub fn beta_entry() { beta_leaf(); }\nfn beta_leaf() {}\n",
            encoding="utf-8",
        )
        if cmd_resolve(res_root, res_specs, scope="domain", dry_run=True) != 0:
            failures.append("Expected `resolve --dry-run` to pass")
        if not (res_specs / "GhDomain" / "Orphan.hs").is_file() or (res_specs / "GhDomain" / "Beta.hs").is_file():
            failures.append("Expected `resolve --dry-run` not to modify files")
        if cmd_resolve(res_root, res_specs, scope="domain", verbose=True, verify=True) != 0:
            failures.append("Expected `resolve --verbose --verify` to pass")
        if (res_specs / "GhDomain" / "Orphan.hs").exists():
            failures.append("Expected `resolve` to prune GhDomain/Orphan.hs")
        if not (res_specs / "GhDomain" / "Beta.hs").is_file():
            failures.append("Expected `resolve` to add GhDomain/Beta.hs")
        beta_txt = (res_specs / "GhDomain" / "Beta.hs").read_text(encoding="utf-8")
        if "-- @target:" in beta_txt or "-- @anchor:" in beta_txt:
            failures.append(f"Expected generated spec to be pure Haskell without @target/@anchor, got:\n{beta_txt}")
        if not design_note.is_file():
            failures.append("Expected `resolve` to preserve hand-written conceptual DesignNote.hs")
        alpha_after = alpha_spec.read_text(encoding="utf-8")
        if "customExpanded" not in alpha_after or "Custom keep note" not in alpha_after:
            failures.append("Expected `resolve` to preserve customExpanded and custom leafOn note")
        if "gone_fn" in alpha_after:
            failures.append("Expected `resolve` to prune gone_fn from GhDomain/Alpha.hs @anchor")
        # Path-based diff infers affected_targets even without -- @target: metadata.
        subprocess.run(["git", "init", "-q"], cwd=str(res_root), check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(res_root), check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=str(res_root), check=True)
        res_diff = compute_spec_diff(res_root, res_specs, "HEAD", staged=False)
        if "crates/gh_domain/src/alpha.rs" not in res_diff["affected_targets"]:  # type: ignore[operator]
            failures.append(f"Expected path-inferred target in diff, got {res_diff['affected_targets']}")
        res_vtxt = (res_specs / VERBOSE_OUTLINE_FILENAME).read_text(encoding="utf-8")
        if "beta_leaf [TERMINAL]" not in res_vtxt:
            failures.append(f"Expected `beta_leaf [TERMINAL]` in resolved OUTLINE_VERBOSE.txt, got:\n{res_vtxt}")
        if cmd_resolve(res_root, res_specs, scope="domain") != 0:
            failures.append("Expected second idempotent `resolve` run to pass")

        # 10. Default scope ("all") scans all crates hierarchically, honoring spec_headers.ini exclusions.
        all_root = root / "all_scope_proj"
        all_root.mkdir(parents=True, exist_ok=True)
        (all_root / CONFIG_FILENAME).write_text(
            "[spec]\n"
            "spec_dir = spec_headers\n"
            "roots = crates/*/src\n"
            "extensions = .rs\n"
            "strip_dirs = crates, src\n"
            "exclude = lib.rs, main.rs, mod.rs\n"
            "max_loc = 200\n",
            encoding="utf-8",
        )
        for crate_name, fname, body in (
            ("gh_domain", "lib.rs", "pub mod rules;\n"),
            ("gh_domain", "rules.rs", "pub fn rule_fn() {}\n"),
            ("gh_app", "main.rs", "fn main() {}\n"),
            ("gh_app", "menu.rs", "pub fn open_menu() {}\n"),
            ("gh_cli", "main.rs", "fn main() {}\n"),
            ("gh_cli", "tool_cmd.rs", "pub fn run_tool() {}\n"),
        ):
            d = all_root / "crates" / crate_name / "src"
            d.mkdir(parents=True, exist_ok=True)
            (d / fname).write_text(body, encoding="utf-8")
        dom_names = {p.name for p in _ext_discover_sources(all_root, scope="domain", explicit_files=())}
        game_names = {p.name for p in _ext_discover_sources(all_root, scope="game", explicit_files=())}
        all_names = {p.name for p in _ext_discover_sources(all_root, scope="all", explicit_files=())}
        if dom_names != {"rules.rs"}:
            failures.append(f"Expected domain scope to find only rules.rs, got {dom_names}")
        if game_names != {"rules.rs", "menu.rs"}:
            failures.append(f"Expected game scope to find rules.rs & menu.rs, got {game_names}")
        if all_names != {"rules.rs", "menu.rs", "tool_cmd.rs"}:
            failures.append(f"Expected all scope to find rules.rs, menu.rs, tool_cmd.rs, got {all_names}")
        all_specs = all_root / DEFAULT_SPEC_DIR
        if cmd_resolve(all_root, all_specs) != 0:
            failures.append("Expected zero-option `resolve` to bootstrap all crates and pass")
        expected_specs = {
            "GhDomain/Rules.hs",
            "GhApp/Menu.hs",
            "GhCli/ToolCmd.hs",
            "Outline.hs",
            "SpecPrelude.hs",
        }
        actual_specs = {p.relative_to(all_specs).as_posix() for p in all_specs.rglob("*.hs")}
        if actual_specs != expected_specs:
            failures.append(f"Expected default resolve specs {expected_specs}, got {actual_specs}")
        outline_after_ext = (all_specs / "Outline.hs").read_text(encoding="utf-8")
        if cmd_resolve(all_root, all_specs) != 0:
            failures.append("Expected repeated `resolve` to pass idempotently")
        if (all_specs / "Outline.hs").read_text(encoding="utf-8") != outline_after_ext:
            failures.append("Expected repeated `resolve` to keep Outline.hs identical")

        # Deleting an unwanted spec file must not break Outline.hs or `check`.
        tool_spec = all_specs / "GhCli" / "ToolCmd.hs"
        tool_spec.unlink()
        if cmd_check(all_root, all_specs, no_ghc=False) != 0:
            failures.append("Expected `check` to pass after deleting an unwanted spec file")
        if cmd_resolve(all_root, all_specs) != 0 or not tool_spec.is_file():
            failures.append("Expected `resolve` to cleanly restore deleted spec when user chooses to sync")

        # Verify legacy flat spec with step* stub migrates cleanly to clean hierarchical module.
        new_menu_spec = all_specs / "GhApp" / "Menu.hs"
        legacy_menu_spec = all_specs / "AppMenuSpec.hs"
        legacy_menu_spec.write_text(
            "{-# LANGUAGE GHC2021 #-}\n"
            "-- @spec-domain: menu\n"
            "-- @target: crates/gh_app/src/menu.rs\n"
            "-- @anchor: crates/gh_app/src/menu.rs :: open_menu\n"
            "module AppMenuSpec (stepAppMenuSpec, openMenuSpec) where\n"
            "import SpecPrelude (leafOn)\n"
            "stepAppMenuSpec :: String -> String\n"
            'stepAppMenuSpec ctx = leafOn ctx "Reverse-extracted outline for crates/gh_app/src/menu.rs (1 fn(s))"\n'
            "openMenuSpec :: String -> String\n"
            'openMenuSpec ctx = leafOn ctx "open_menu: pub fn open_menu()"\n',
            encoding="utf-8",
        )
        new_menu_spec.unlink()
        if cmd_resolve(all_root, all_specs) != 0:
            failures.append("Expected legacy flat -> clean hierarchical `resolve` migration to pass")
        if legacy_menu_spec.exists() or not new_menu_spec.is_file():
            failures.append("Expected AppMenuSpec.hs to migrate to GhApp/Menu.hs")
        menu_txt = new_menu_spec.read_text(encoding="utf-8")
        if "openMenu" not in menu_txt or "stepAppMenuSpec" in menu_txt:
            failures.append(f"Expected clean function name `openMenu` without legacy step stub, got:\n{menu_txt}")

        # 11. resolve performs declaration-level ADD / DELETE / MODIFY for pure auto and mixed custom specs.
        mod_root = root / "resolve_modify_proj"
        mod_src = mod_root / "crates" / "gh_domain" / "src"
        mod_src.mkdir(parents=True)
        (mod_src / "pure_mod.rs").write_text(
            "pub enum OldKind { A, B }\n"
            "pub struct Item { pub hp: i32 }\n"
            "pub fn removed_fn() {}\n"
            "pub fn changed_fn(x: i32) -> i32 { x }\n",
            encoding="utf-8",
        )
        (mod_src / "mixed_mod.rs").write_text(
            "pub fn keep_fn() {}\n"
            "pub fn old_stub() {}\n"
            "pub fn sig_changed(a: i32) -> i32 { a }\n",
            encoding="utf-8",
        )
        mod_specs = mod_root / DEFAULT_SPEC_DIR
        if cmd_extract(mod_root, mod_specs, verify=True) != 0:
            failures.append("Expected initial extract for resolve-modify self-test to pass")
        mixed_spec_path = mod_specs / "GhDomain" / "MixedMod.hs"
        mixed_orig = mixed_spec_path.read_text(encoding="utf-8")
        mixed_custom = mixed_orig.replace(
            'keepFn ctx = leafOn ctx "keep_fn: pub fn keep_fn()"',
            'keepFn ctx = leafOn ctx "Keep custom mixed note"',
        )
        mixed_spec_path.write_text(mixed_custom, encoding="utf-8")

        (mod_src / "pure_mod.rs").write_text(
            "pub struct Item { pub hp: i32, pub mana: i32 }\n"
            "pub struct FreshType { pub ok: bool }\n"
            "pub fn changed_fn(x: i32, y: i32) -> i32 { x + y }\n"
            "pub fn brand_new_fn() {}\n",
            encoding="utf-8",
        )
        (mod_src / "mixed_mod.rs").write_text(
            "pub fn keep_fn() {}\n"
            "pub fn sig_changed(a: i32, b: i32) -> i32 { a + b }\n"
            "pub fn newly_added() {}\n",
            encoding="utf-8",
        )
        if cmd_resolve(mod_root, mod_specs) != 0:
            failures.append("Expected declaration-level `resolve` to pass")
        pure_after = (mod_specs / "GhDomain" / "PureMod.hs").read_text(encoding="utf-8")
        for must_have in ("FreshType", "mana", "brandNewFn", "x: i32, y: i32"):
            if must_have not in pure_after:
                failures.append(f"Expected `{must_have}` in resolved GhDomain/PureMod.hs, got:\n{pure_after}")
        for must_gone in ("OldKind", "removedFn"):
            if must_gone in pure_after:
                failures.append(f"Expected `{must_gone}` removed from resolved GhDomain/PureMod.hs, got:\n{pure_after}")
        mixed_after = mixed_spec_path.read_text(encoding="utf-8")
        for must_have in (
            "Keep custom mixed note",
            "a: i32, b: i32",
            "newlyAdded",
        ):
            if must_have not in mixed_after:
                failures.append(f"Expected `{must_have}` in resolved GhDomain/MixedMod.hs, got:\n{mixed_after}")
        if "oldStub" in mixed_after:
            failures.append(f"Expected `oldStub` removed from resolved GhDomain/MixedMod.hs, got:\n{mixed_after}")
        if cmd_resolve(mod_root, mod_specs) != 0:
            failures.append("Expected second idempotent resolve-modify run to pass")
        if (mod_specs / "GhDomain" / "PureMod.hs").read_text(encoding="utf-8") != pure_after:
            failures.append("Expected GhDomain/PureMod.hs to be unchanged on second resolve")
        if mixed_spec_path.read_text(encoding="utf-8") != mixed_after:
            failures.append("Expected GhDomain/MixedMod.hs to be unchanged on second resolve")

        # 12. Without spec_headers.ini, zero files are silently excluded (empty lib.rs compiles cleanly).
        no_ini_root = root / "no_ini_proj"
        no_ini_src = no_ini_root / "crates" / "core" / "src"
        no_ini_src.mkdir(parents=True)
        (no_ini_src / "lib.rs").write_text("pub mod util;\n", encoding="utf-8")
        (no_ini_src / "util.rs").write_text("pub fn map() {}\npub fn init() {}\n", encoding="utf-8")
        no_ini_specs = no_ini_root / DEFAULT_SPEC_DIR
        if cmd_resolve(no_ini_root, no_ini_specs) != 0:
            failures.append("Expected no-ini `resolve` including empty lib.rs and Prelude-named fns to pass")
        no_ini_files = {p.relative_to(no_ini_specs).as_posix() for p in no_ini_specs.rglob("*.hs")}
        if no_ini_files != {"Core/Lib.hs", "Core/Util.hs", "Outline.hs", "SpecPrelude.hs"}:
            failures.append(f"Expected zero silent exclusions without .ini, got {no_ini_files}")
        util_txt = (no_ini_specs / "Core" / "Util.hs").read_text(encoding="utf-8")
        if "map'" not in util_txt or "init'" not in util_txt:
            failures.append(f"Expected Prelude collisions escaped with `'`, got:\n{util_txt}")
        # Hyphenated package names (e.g. dlv-app) convert to valid PascalCase module segments (DlvApp).
        hyph_root = root / "hyph_proj"
        hyph_src = hyph_root / "packages" / "dlv-app" / "src" / "App"
        hyph_src.mkdir(parents=True)
        (hyph_src / "Menu.hs").write_text(
            "module App.Menu where\nopenMenu :: Int -> Int\nopenMenu x = x\n",
            encoding="utf-8",
        )
        hyph_specs = hyph_root / DEFAULT_SPEC_DIR
        if cmd_resolve(hyph_root, hyph_specs) != 0:
            failures.append("Expected hyphenated package `resolve` to produce valid module and pass GHC")
        hyph_menu = hyph_specs / "DlvApp" / "App" / "Menu.hs"
        if not hyph_menu.is_file() or "module DlvApp.App.Menu" not in hyph_menu.read_text(encoding="utf-8"):
            failures.append(f"Expected DlvApp/App/Menu.hs with `module DlvApp.App.Menu`, got {[p.relative_to(hyph_specs).as_posix() for p in hyph_specs.rglob('*.hs')]}")

        # 13. Full box-drawing outline (all [LEAF] intents + source call graphs), summary subcommand, and prefix filter.
        fmt_data = {
            "modules": [
                {
                    "module": "Outline",
                    "path": "spec_headers/Outline.hs",
                    "domain": "",
                    "entry": "main",
                    "loc": 20,
                    "targets": [],
                    "types": ["OutlineState"],
                    "expanded": 0,
                    "leaves": 1,
                    "inline_leaves": 0,
                    "tree": ['  - main [ENTRY / LEAF: "Top-level"]'],
                },
                {
                    "module": "Pkg.Sub.Mod",
                    "path": "spec_headers/Pkg/Sub/Mod.hs",
                    "domain": "",
                    "entry": None,
                    "loc": 42,
                    "targets": [],
                    "types": ["Alpha", "Beta"],
                    "expanded": 1,
                    "leaves": 2,
                    "inline_leaves": 0,
                    "tree": [
                        "  - run [EXPANDED]",
                        '    - helper [LEAF: "Do work"]',
                        '  - extra [LEAF: "Extra fn"]',
                    ],
                },
            ]
        }
        fmt_calls = {
            "Pkg.Sub.Mod": [
                {
                    "target": "src/mod.rs",
                    "tree": [
                        "  - entry [ENTRY]",
                        "    - helper_a [TERMINAL]",
                        "    - leaf_fn [TERMINAL]",
                    ],
                }
            ]
        }
        full_txt = "\n".join(format_outline_tree(fmt_data, "spec_headers", call_graphs=fmt_calls))
        for tok in (
            "spec_headers/ (2 modules, 62 LOC)",
            "├── Outline.hs (20 LOC) [entry: main] ── OutlineState",
            "└── Pkg/ (1 module)",
            "    └── Sub/ (1 module)",
            "        └── Mod.hs (42 LOC) ── Alpha, Beta",
            "├── spec: (expanded=1 leaf=2 inline_leaf=0)",
            "│   ├── run [EXPANDED]",
            '│   │   └── helper [LEAF: "Do work"]',
            '│   └── extra [LEAF: "Extra fn"]',
            "└── calls: src/mod.rs",
            "    └── entry [ENTRY]",
            "        ├── helper_a [TERMINAL]",
            "        └── leaf_fn [TERMINAL]",
        ):
            if tok not in full_txt:
                failures.append(f"Expected `{tok}` in full outline tree, got:\n{full_txt}")
        if "fns:" in full_txt or "leaves:" in full_txt:
            failures.append(f"Full outline must NOT summarize into fns:/leaves:, got:\n{full_txt}")
        summary_txt = "\n".join(format_summary_tree(fmt_data, "spec_headers"))
        for tok in (
            "spec_headers/ (2 modules, 62 LOC)",
            "├── run [EXPANDED]",
            '│   └── helper [LEAF: "Do work"]',
            "└── leaves: extra",
        ):
            if tok not in summary_txt:
                failures.append(f"Expected `{tok}` in summary tree, got:\n{summary_txt}")
        v_txt = "\n".join(format_verbose_outline_tree(
            [{"module": "Pkg.Sub.Mod", "path": "spec_headers/Pkg/Sub/Mod.hs", "targets": fmt_calls["Pkg.Sub.Mod"]}],
            "spec_headers",
        ))
        for tok in ("├── ", "└── ", "Mod.hs → src/mod.rs", "entry [ENTRY]", "leaf_fn [TERMINAL]"):
            if tok not in v_txt:
                failures.append(f"Expected `{tok}` in verbose outline tree, got:\n{v_txt}")
        pkg_root = root / "pkg_filter_proj"
        pkg_sub = pkg_root / "spec_headers" / "Pkg" / "Sub"
        pkg_sub.mkdir(parents=True)
        (pkg_sub / "Mod.hs").write_text(
            "module Pkg.Sub.Mod (f) where\nimport SpecPrelude (leaf)\nf :: Int -> Int\nf _ = leaf \"x\"\n",
            encoding="utf-8",
        )
        (pkg_root / "spec_headers" / "Other.hs").write_text(
            "module Other (g) where\nimport SpecPrelude (leaf)\ng :: Int -> Int\ng _ = leaf \"y\"\n",
            encoding="utf-8",
        )
        pkg_filtered = build_outline_data(
            load_spec_modules(pkg_root, pkg_root / "spec_headers"),
            "Pkg",
            spec_dir_rel="spec_headers",
        )
        pkg_names = [m["module"] for m in pkg_filtered["modules"]]  # type: ignore[index]
        if pkg_names != ["Pkg.Sub.Mod"]:
            failures.append(f"Expected directory prefix filter 'Pkg' to match ['Pkg.Sub.Mod'], got {pkg_names}")
        if cmd_summary(pkg_root, pkg_root / "spec_headers", file_filter="Pkg", as_json=False) != 0:
            failures.append("Expected `cmd_summary` to succeed on directory prefix filter 'Pkg'")

        # 14. Automatic tee logging to tmp/<YYYYMMDD_HHMMSS>_spec_tool_<tag>.log (and --no-log).
        if main(["--root", str(pkg_root), "summary", "--file", "Pkg"]) != 0:
            failures.append("Expected `main summary --file Pkg` to succeed with tee logging")
        if main(["--root", str(pkg_root), "outline", "--file", "Pkg", "--json"]) != 0:
            failures.append("Expected `main outline --file Pkg --json` to succeed with tee logging")
        log_dir = pkg_root / "tmp"
        log_files = sorted(log_dir.glob("*_spec_tool_*.log")) if log_dir.is_dir() else []
        sum_logs = [p for p in log_files if "_spec_tool_summary_Pkg" in p.name]
        json_logs = [p for p in log_files if "_spec_tool_outline_Pkg_json" in p.name]
        if len(sum_logs) != 1 or len(json_logs) != 1:
            failures.append(f"Expected 1 summary and 1 outline json log in {log_dir}, got {[p.name for p in log_files]}")
        else:
            sum_txt = sum_logs[0].read_text(encoding="utf-8")
            if "Mod.hs" not in sum_txt or "fns: f" not in sum_txt:
                failures.append(f"Unexpected summary log contents:\n{sum_txt}")
            try:
                parsed_log = json.loads(json_logs[0].read_text(encoding="utf-8"))
                if not parsed_log.get("modules"):
                    failures.append(f"Expected non-empty modules in JSON log, got {parsed_log}")
            except json.JSONDecodeError as exc:
                failures.append(f"Expected clean JSON in outline log, got error {exc}")
        before_count = len(log_files)
        if main(["--root", str(pkg_root), "--no-log", "summary", "--file", "Pkg"]) != 0:
            failures.append("Expected `main --no-log summary` to succeed")
        after_logs = sorted(log_dir.glob("*_spec_tool_*.log")) if log_dir.is_dir() else []
        if len(after_logs) != before_count:
            failures.append(f"Expected --no-log not to create extra logs, got {before_count} -> {len(after_logs)}")

        # 15. Nix-style Declarative SpecDerivation, GHC undefined trap, standalone verifySpecs, & resolve protection.
        nix_root = root / "nix_proj"
        nix_src = nix_root / "crates" / "gh_domain" / "src"
        nix_src.mkdir(parents=True)
        (nix_root / "assets").mkdir(parents=True)
        (nix_root / "assets" / "palette.txt").write_text("gold\n", encoding="utf-8")
        (nix_src / "decl_mod.rs").write_text(
            "#[derive(schemars::JsonSchema)]\npub struct HeroState { pub hp: i32 }\npub fn hero_step() {}\n",
            encoding="utf-8",
        )
        (nix_src / "auto_mod.rs").write_text("pub fn auto_fn() {}\n", encoding="utf-8")
        nix_specs = nix_root / DEFAULT_SPEC_DIR
        nix_specs.mkdir(parents=True)
        (nix_specs / "SpecPrelude.hs").write_text(EXTRACT_PRELUDE_SRC, encoding="utf-8")
        decl_dir = nix_specs / "GhDomain"
        decl_dir.mkdir(parents=True)
        decl_spec_path = decl_dir / "DeclMod.hs"
        decl_spec_src = (
            "{-# LANGUAGE GHC2021 #-}\n"
            "module GhDomain.DeclMod (spec, calcDamage, pendingStep) where\n"
            "import SpecPrelude\n"
            "calcDamage :: Int -> Int\n"
            'calcDamage x = requires (x >= 0) "non-negative" x |> ensures (>= 0) "non-negative"\n'
            "pendingStep :: String -> String\n"
            'pendingStep ctx = produces (MustExport ["hero_step"]) (leafOn ctx "pending hero tick")\n'
            "spec :: SpecDerivation\n"
            'spec = mkSpec "GhDomain.DeclMod"\n'
            '  |> withOutputs [TargetFile "crates/gh_domain/src/decl_mod.rs", MustExport ["HeroState", "hero_step"], JsonSchema "HeroState", AssetFile "assets/palette.txt"]\n'
            '  |> withRules [Invariant "Pure domain logic"]\n'
            '  |> withAssertions [Assert "damage identity" (calcDamage 5 == 5)]\n'
        )
        decl_spec_path.write_text(decl_spec_src, encoding="utf-8")
        (decl_dir / "AutoMod.hs").write_text(
            "{-# LANGUAGE GHC2021 #-}\n"
            "module GhDomain.AutoMod (autoFn) where\n"
            "import SpecPrelude (leafOn)\n"
            "autoFn :: String -> String\n"
            'autoFn ctx = leafOn ctx "auto_fn: pub fn auto_fn()"\n',
            encoding="utf-8",
        )
        (nix_specs / "Outline.hs").write_text(
            "{-# LANGUAGE GHC2021 #-}\n"
            "module Outline (main, specExamples) where\n"
            "import SpecPrelude\n"
            "import qualified GhDomain.DeclMod as DeclMod\n"
            "specExamples :: [(String, String)]\n"
            'specExamples = [("calc", show (DeclMod.calcDamage 7)), ("step", DeclMod.pendingStep "ctx")]\n'
            "main :: IO ()\n"
            "main = verifySpecs [DeclMod.spec] specExamples\n",
            encoding="utf-8",
        )
        if cmd_check(nix_root, nix_specs, no_ghc=False) != 0:
            failures.append("Expected Nix-style SpecPrelude & Declarative spec to pass cmd_check")
        if cmd_check_anchors(nix_root, nix_specs, strict=True) != 0:
            failures.append("Expected Nix-style deliverables to pass check-anchors --strict")
        if cmd_run(nix_root, nix_specs) != 0:
            failures.append("Expected Nix-style Outline.main IO () to pass cmd_run")
        ghc_bin = shutil.which("ghc")
        if ghc_bin:
            st_proc = subprocess.run(
                [ghc_bin, "-e", "Outline.main", f"-i{nix_specs}", str(nix_specs / "Outline.hs")],
                cwd=str(nix_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if st_proc.returncode != 0 or "[spec-verify:PASS]" not in st_proc.stdout:
                failures.append(f"Expected standalone ghc -e Outline.main to pass, got rc={st_proc.returncode}\n{st_proc.stdout}\n{st_proc.stderr}")
            if _find_leaked_artifacts(nix_root, nix_specs):
                failures.append("Expected standalone ghc -e Outline.main to leave zero .hi/.o artifacts")
            # Compile-time undefined trap: open import SpecPrelude (GHC ambiguity error).
            trap_open = nix_root / "TrapOpen.hs"
            trap_open.write_text("module TrapOpen where\nimport SpecPrelude\nf :: Int\nf = undefined\n", encoding="utf-8")
            if not run_ghc_check(nix_root, nix_specs, [nix_specs / "SpecPrelude.hs", trap_open]):
                failures.append("Expected open `import SpecPrelude` to block bare `undefined` in GHC")
            # Compile-time undefined trap: NoImplicitPrelude (custom TypeError message).
            trap_noimp = nix_root / "TrapNoImp.hs"
            trap_noimp.write_text(
                "{-# LANGUAGE NoImplicitPrelude #-}\nmodule TrapNoImp where\nimport SpecPrelude\nf :: Int\nf = undefined\n",
                encoding="utf-8",
            )
            trap_noimp_errs = run_ghc_check(nix_root, nix_specs, [nix_specs / "SpecPrelude.hs", trap_noimp])
            if not trap_noimp_errs or "disallowed in specs" not in "\n".join(trap_noimp_errs):
                failures.append(f"Expected NoImplicitPrelude custom TypeError for undefined, got: {trap_noimp_errs}")
        # Negative runtime checks via Outline.main.
        bad_nix = nix_root / "bad_outline"
        bad_nix.mkdir(parents=True)
        for bname, bbody in (
            ("empty_leaf", 'verifySpecs [] [("e", leaf "   ")]'),
            ("bad_req", 'verifySpecs [] [("r", show (requires False "nope" (1 :: Int)))]'),
            ("bad_ens", 'verifySpecs [] [("e", show (ensures (> 0) "pos" (-1 :: Int)))]'),
            ("bad_assert", 'verifySpecs [mkSpec "Bad" |> withAssertions [Assert "bad" False]] []'),
            ("missing_tgt", 'verifySpecs [mkSpec "Bad" |> withOutputs [TargetFile "crates/missing.rs"]] []'),
            ("missing_sym", 'verifySpecs [mkSpec "Bad" |> withOutputs [TargetFile "crates/gh_domain/src/decl_mod.rs", MustExport ["NoSuchSym"]]] []'),
            ("missing_schema", 'verifySpecs [mkSpec "Bad" |> withOutputs [TargetFile "crates/gh_domain/src/decl_mod.rs", JsonSchema "NoSuchSchema"]] []'),
            ("missing_asset", 'verifySpecs [mkSpec "Bad" |> withOutputs [AssetFile "assets/missing.bin"]] []'),
        ):
            bdir = bad_nix / bname
            bdir.mkdir(parents=True)
            (bdir / "SpecPrelude.hs").write_text(EXTRACT_PRELUDE_SRC, encoding="utf-8")
            (bdir / "Outline.hs").write_text(
                f"module Outline (main) where\nimport SpecPrelude\nmain :: IO ()\nmain = {bbody}\n",
                encoding="utf-8",
            )
            if cmd_run(nix_root, bdir) == 0:
                failures.append(f"Expected negative verifySpecs scenario `{bname}` to fail")
        # Missing deliverable symbol must also fail check-anchors --strict.
        miss_anc = bad_nix / "missing_sym"
        if cmd_check_anchors(nix_root, miss_anc, strict=True) == 0:
            failures.append("Expected check-anchors --strict to fail on missing MustExport symbol")
        # Declarative protection under resolve while AutoInventory sibling updates normally.
        (nix_src / "decl_mod.rs").write_text(
            "#[derive(schemars::JsonSchema)]\npub struct HeroState { pub hp: i32 }\npub fn hero_step() {}\npub fn trivial_getter() -> bool { true }\n",
            encoding="utf-8",
        )
        (nix_src / "auto_mod.rs").write_text("pub fn auto_fn() {}\npub fn auto_extra() {}\n", encoding="utf-8")
        if cmd_resolve(nix_root, nix_specs, scope="domain", verify=False) != 0:
            failures.append("Expected resolve on mixed Declarative + AutoInventory project to pass")
        if decl_spec_path.read_text(encoding="utf-8") != decl_spec_src:
            failures.append("Expected Declarative spec to remain byte-for-byte unchanged after resolve")
        if "autoExtra" not in (decl_dir / "AutoMod.hs").read_text(encoding="utf-8"):
            failures.append("Expected AutoInventory sibling spec to track new auto_extra function")

        # Verify `specProjectConfig` in SpecPrelude.hs works without any spec_headers.ini file.
        cfg_root = root / "prelude_cfg_proj"
        cfg_src = cfg_root / "crates" / "gh_domain" / "src"
        cfg_src.mkdir(parents=True)
        (cfg_src / "lib.rs").write_text("pub mod kept;\n", encoding="utf-8")
        (cfg_src / "skip_me.rs").write_text("pub fn skipped() {}\n", encoding="utf-8")
        (cfg_src / "kept.rs").write_text("pub fn kept_fn() {}\n", encoding="utf-8")
        cfg_specs = cfg_root / DEFAULT_SPEC_DIR
        cfg_specs.mkdir(parents=True)
        custom_prelude = (
            EXTRACT_PRELUDE_SRC.replace(
                'roots = ["crates/*/src", "packages/*/src", "src"]',
                'roots = ["crates/*/src"]',
            )
            .replace('extensions = [".rs", ".hs"]', 'extensions = [".rs"]')
            .replace('stripDirs = ["crates", "packages", "src"]', 'stripDirs = ["crates", "src"]')
            .replace("exclude = []", 'exclude = ["lib.rs", "skip_me.rs"]')
        )
        (cfg_specs / "SpecPrelude.hs").write_text(custom_prelude, encoding="utf-8")
        loaded_cfg = load_spec_config(cfg_root)
        if loaded_cfg.exclude != ["lib.rs", "skip_me.rs"] or loaded_cfg.extensions != [".rs"]:
            failures.append(f"Expected load_spec_config to read SpecPrelude.specProjectConfig, got {loaded_cfg}")
        (cfg_specs / "Placeholder.hs").write_text(
            "module Placeholder (p) where\nimport SpecPrelude\np :: Int\np = 1\n",
            encoding="utf-8",
        )
        if cmd_resolve(cfg_root, cfg_specs, verify=False) != 0:
            failures.append("Expected resolve using SpecPrelude.specProjectConfig (no .ini) to pass")
        if (cfg_specs / "GhDomain" / "SkipMe.hs").exists() or (cfg_specs / "GhDomain" / "Lib.hs").exists():
            failures.append("Expected SpecPrelude.specProjectConfig exclusions to skip lib.rs and skip_me.rs")
        if not (cfg_specs / "GhDomain" / "Kept.hs").is_file():
            failures.append("Expected SpecPrelude.specProjectConfig to generate GhDomain/Kept.hs")

    if failures:
        print("[spec-tool:SELFTEST-FAIL]")
        for f in failures:
            print("  " + f)
        return 1
    print("[spec-tool:SELFTEST-PASS] checks=15 violations=0")
    return 0


class _TeeStream:
    def __init__(self, orig: object, log_fp: object) -> None:
        self._orig = orig
        self._log_fp = log_fp

    def write(self, s: str) -> int:
        self._orig.write(s)  # type: ignore[attr-defined]
        self._log_fp.write(s)  # type: ignore[attr-defined]
        return len(s)

    def writelines(self, lines: Sequence[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._orig.flush()  # type: ignore[attr-defined]
        self._log_fp.flush()  # type: ignore[attr-defined]

    def isatty(self) -> bool:
        fn = getattr(self._orig, "isatty", None)
        return bool(fn()) if callable(fn) else False

    def __getattr__(self, name: str) -> object:
        return getattr(self._orig, name)


def _sanitize_log_segment(raw: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    return cleaned[:max_len].strip("_")


def _build_log_tag(args: argparse.Namespace) -> str:
    parts: List[str] = ["self-test"] if args.self_test else [str(args.cmd)]
    if not args.self_test:
        cmd = args.cmd
        if cmd in ("outline", "summary"):
            if getattr(args, "file", None):
                parts.append(str(args.file))
            if getattr(args, "expand_imports", False):
                parts.append("expand")
            if getattr(args, "verbose", False):
                parts.append("verbose")
            if getattr(args, "json", False):
                parts.append("json")
        elif cmd == "check":
            if getattr(args, "no_ghc", False):
                parts.append("no-ghc")
        elif cmd == "diff":
            if getattr(args, "staged", False):
                parts.append("staged")
            base = getattr(args, "base", "HEAD")
            if base and base != "HEAD":
                parts.append(str(base))
            if getattr(args, "json", False):
                parts.append("json")
        elif cmd == "run":
            if getattr(args, "module", None):
                parts.append(str(args.module))
            if getattr(args, "expr", None):
                parts.append(str(args.expr))
        elif cmd == "check-anchors":
            if getattr(args, "strict", False):
                parts.append("strict")
        elif cmd == "resolve":
            if getattr(args, "scope", "all") != "all":
                parts.append(str(args.scope))
            if getattr(args, "dry_run", False):
                parts.append("dry-run")
            if getattr(args, "verbose", False):
                parts.append("verbose")
        elif cmd == "extract":
            files = getattr(args, "files", None) or []
            if files:
                parts.append(pathlib.Path(str(files[0])).stem)
            elif getattr(args, "scope", "all") != "all":
                parts.append(str(args.scope))
            if getattr(args, "verbose", False):
                parts.append("verbose")
        elif cmd == "build":
            if getattr(args, "out", None):
                parts.append(pathlib.Path(str(args.out)).stem)

    sanitized = [s for p in parts if (s := _sanitize_log_segment(p))]
    tag = "_".join(sanitized) or "run"
    return tag[:64].strip("_") or "run"


def _allocate_log_path(root: pathlib.Path, tag: str) -> pathlib.Path:
    tmp_dir = root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    candidate = tmp_dir / f"{stamp}_spec_tool_{tag}.log"
    n = 1
    while candidate.exists():
        candidate = tmp_dir / f"{stamp}_spec_tool_{tag}_{n}.log"
        n += 1
    return candidate


def main(
    argv: Optional[Sequence[str]] = None,
    default_root: Optional[pathlib.Path] = None,
) -> int:
    effective_root = default_root if default_root is not None else pathlib.Path.cwd()
    ap = argparse.ArgumentParser(description="Outliner-style Haskell Super Header tool.")
    ap.add_argument("--root", type=pathlib.Path, default=effective_root, help="Project root directory.")
    ap.add_argument("--spec-dir", type=str, default=None, help="Relative spec headers directory (defaults to spec_headers.ini or spec_headers).")
    ap.add_argument("--no-log", action="store_true", help="Disable writing execution output log to tmp/.")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic self-tests.")
    sub = ap.add_subparsers(dest="cmd")

    p_chk = sub.add_parser("check", help="Validate outline rules and run ghc -fno-code.")
    p_chk.add_argument("--no-ghc", action="store_true", help="Skip ghc invocation.")

    p_bld = sub.add_parser("build", help="Compile & link spec_headers/*.hs into a native binary.")
    p_bld.add_argument("--out", type=pathlib.Path, default=None, help="Optional output binary path.")

    p_run = sub.add_parser("run", help="Run Outline.specExamples or a 1-line pure Haskell expression.")
    p_run.add_argument("expr", nargs="?", default=None, help="Optional 1-line pure Haskell expression.")
    p_run.add_argument("-m", "--module", type=str, default=None, help="Restrict scope to a single spec module.")

    p_out = sub.add_parser(
        "outline",
        help="Print full hierarchical spec ([EXPANDED]/[LEAF]) and source call-graph tree.",
    )
    p_out.add_argument("--file", type=str, default=None, help="Filter by module, filename, or directory prefix.")
    p_out.add_argument("--expand-imports", action="store_true", help="Recursively expand imported spec functions.")
    p_out.add_argument(
        "--verbose",
        action="store_true",
        help="Accepted for compatibility; full source call graphs are included by default (use with --json for call-graph-only JSON).",
    )
    p_out.add_argument("--json", action="store_true", help="Output JSON.")

    p_sum = sub.add_parser("summary", help="Print compact hierarchical directory/module overview.")
    p_sum.add_argument("--file", type=str, default=None, help="Filter by module, filename, or directory prefix.")
    p_sum.add_argument("--json", action="store_true", help="Output JSON.")

    p_dif = sub.add_parser("diff", help="Summarize spec git diff as Intent Delta.")
    p_dif.add_argument("--base", type=str, default="HEAD", help="Git base ref.")
    p_dif.add_argument("--staged", action="store_true", help="Compare staged diff only.")
    p_dif.add_argument("--json", action="store_true", help="Output JSON.")

    p_anc = sub.add_parser("check-anchors", help="Verify @anchor symbol existence.")
    p_anc.add_argument("--strict", action="store_true", help="Exit 1 on any missing anchor.")

    p_res = sub.add_parser("resolve", help="Sync specs with source code and verify (no flags needed).")
    p_res.add_argument("--scope", choices=["all", "game", "domain"], default="all", help="Source scan scope (default: all).")
    p_res.add_argument("--dry-run", action="store_true", help="Preview drift actions without writing files.")
    p_res.add_argument(
        "--verbose",
        action="store_true",
        help=f"Also generate/refresh full call-stack outline ({VERBOSE_OUTLINE_FILENAME}).",
    )
    p_res.add_argument("--verify", action="store_true", default=True, help="Run check and check-anchors --strict after resolve (default: on).")
    p_res.add_argument("--no-verify", action="store_true", help="Skip automatic check and check-anchors after resolve.")

    p_ext = sub.add_parser("extract", help="Bootstrap spec_headers/*.hs from source code.")
    p_ext.add_argument("--scope", choices=["all", "game", "domain"], default="all", help="Source scan scope (default: all).")
    p_ext.add_argument("--files", nargs="*", default=[], help="Explicit source file paths instead of --scope.")
    p_ext.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to --spec-dir).")
    p_ext.add_argument("--force", action="store_true", help="Overwrite existing *.hs files in target dir.")
    p_ext.add_argument("--verify", action="store_true", help="Run check/check-anchors/outline/run after extract.")
    p_ext.add_argument(
        "--verbose",
        action="store_true",
        help=f"Also write full source call-stack outline file ({VERBOSE_OUTLINE_FILENAME}).",
    )

    args = ap.parse_args(argv)
    if not args.self_test and args.cmd is None:
        ap.print_help()
        return 1

    root = args.root.resolve()

    def _run_dispatched() -> int:
        if args.self_test:
            return run_self_test()
        cfg = load_spec_config(root, spec_dir_override=args.spec_dir)
        spec_dir = root / cfg.spec_dir
        if args.cmd == "check":
            return cmd_check(root, spec_dir, no_ghc=args.no_ghc, max_loc=cfg.max_loc)
        if args.cmd == "build":
            return cmd_build(root, spec_dir, out_bin=args.out)
        if args.cmd == "run":
            return cmd_run(root, spec_dir, expr=args.expr, module=args.module)
        if args.cmd == "outline":
            return cmd_outline(
                root,
                spec_dir,
                file_filter=args.file,
                as_json=args.json,
                expand_imports=args.expand_imports,
                verbose=args.verbose,
            )
        if args.cmd == "summary":
            return cmd_summary(
                root,
                spec_dir,
                file_filter=args.file,
                as_json=args.json,
            )
        if args.cmd == "diff":
            return cmd_diff(root, spec_dir, base=args.base, staged=args.staged, as_json=args.json)
        if args.cmd == "check-anchors":
            return cmd_check_anchors(root, spec_dir, strict=args.strict)
        if args.cmd == "resolve":
            return cmd_resolve(
                root,
                spec_dir,
                scope=args.scope,
                dry_run=args.dry_run,
                verbose=args.verbose,
                verify=not args.no_verify,
                cfg=cfg,
            )
        if args.cmd == "extract":
            out_dir = (
                (pathlib.Path(args.out_dir) if pathlib.Path(args.out_dir).is_absolute() else root / args.out_dir)
                if args.out_dir
                else spec_dir
            )
            return cmd_extract(
                root,
                out_dir,
                scope=args.scope,
                explicit_files=args.files,
                force=args.force,
                verify=args.verify,
                verbose=args.verbose,
                cfg=cfg,
            )
        ap.print_help()
        return 1

    if args.no_log:
        return _run_dispatched()

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    log_path: Optional[pathlib.Path] = None
    log_fp = None
    try:
        try:
            tag = _build_log_tag(args)
            log_path = _allocate_log_path(root, tag)
            log_fp = log_path.open("w", encoding="utf-8")
        except OSError as exc:
            print(f"[spec-log:WARN] failed to open log file: {exc}", file=orig_stderr)
            log_path = None
            log_fp = None

        if log_fp is not None:
            sys.stdout = _TeeStream(orig_stdout, log_fp)  # type: ignore[assignment]
            sys.stderr = _TeeStream(orig_stderr, log_fp)  # type: ignore[assignment]

        rc = _run_dispatched()
    finally:
        if log_fp is not None:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            sys.stdout = orig_stdout
            sys.stderr = orig_stderr
            log_fp.close()

    if log_path is not None:
        try:
            rel_log = log_path.relative_to(root).as_posix()
        except ValueError:
            rel_log = str(log_path)
        print(f"[spec-log] {rel_log}", file=orig_stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
