"""Stdlib-only asset layer manifest loader, stack resolver, and Blender export confinement (`ADR-012`).

Mirrors the validation rules in `crates/core_schema/src/asset_layer.rs` and
`crates/engine_runtime/src/vfs/layer_stack.rs`. Does not import `bpy` at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

ASSET_LAYER_FILE_NAME = "asset_layer.json"
ASSET_LAYER_SCHEMA_VERSION = 1
MAX_LAYER_DEPTH = 8
_IDENT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class AssetLayerError(Exception):
    """Raised when an asset layer manifest, stack, or export path violates layer rules."""


@dataclass(frozen=True)
class AssetLayer:
    layer_id: str
    kind: str
    root: Path
    mounts: Dict[str, str]
    source_dir: Optional[str] = None
    parents: Tuple[str, ...] = ()
    allowed_overrides: Tuple[str, ...] = ()
    extra: Dict[str, object] = field(default_factory=dict)

    def mount_dir(self, prefix: str) -> Path:
        if prefix not in self.mounts:
            raise AssetLayerError(
                f"prefix '{prefix}' is not mounted by layer '{self.layer_id}' "
                f"(owned: {sorted(self.mounts.keys())})"
            )
        return (self.root / self.mounts[prefix]).resolve()


def _normalize_logical_path(raw: str) -> str:
    if "\x00" in raw:
        raise AssetLayerError(f"logical path '{raw}' contains NUL byte")
    if ":" in raw:
        raise AssetLayerError(f"logical path '{raw}' contains forbidden separator ':'")
    replaced = raw.replace("\\", "/")
    parts: List[str] = []
    for seg in replaced.split("/"):
        if seg == "" or seg == ".":
            continue
        if seg == "..":
            raise AssetLayerError(f"logical path '{raw}' must not contain '..'")
        parts.append(seg)
    if not parts:
        raise AssetLayerError(f"logical path '{raw}' is empty after normalization")
    return "/".join(parts)


def _validate_rel_dir(layer_id: str, field_name: str, raw: object) -> str:
    if not isinstance(raw, str):
        raise AssetLayerError(f"layer '{layer_id}': {field_name} must be a string")
    if raw.startswith("/") or raw.startswith("\\"):
        raise AssetLayerError(f"layer '{layer_id}': {field_name} '{raw}' must be a relative path")
    try:
        return _normalize_logical_path(raw)
    except AssetLayerError as exc:
        raise AssetLayerError(f"layer '{layer_id}': invalid {field_name}: {exc}") from exc


def _validate_and_build(raw_data: dict, root: Path) -> AssetLayer:
    if not isinstance(raw_data, dict):
        raise AssetLayerError(f"manifest at '{root}' must be a JSON object")

    schema_version = raw_data.get("schema_version")
    if schema_version != ASSET_LAYER_SCHEMA_VERSION or isinstance(schema_version, bool):
        raise AssetLayerError(
            f"unsupported schema_version {schema_version!r} (expected {ASSET_LAYER_SCHEMA_VERSION})"
        )

    layer_id = raw_data.get("layer_id")
    if not isinstance(layer_id, str) or not _IDENT_RE.match(layer_id):
        raise AssetLayerError(f"layer_id {layer_id!r} must match ^[a-z0-9][a-z0-9_-]*$")

    kind = raw_data.get("kind")
    if kind not in ("engine", "game"):
        raise AssetLayerError(f"layer '{layer_id}': kind {kind!r} must be 'engine' or 'game'")

    raw_mounts = raw_data.get("mounts")
    if not isinstance(raw_mounts, list) or not raw_mounts:
        raise AssetLayerError(f"layer '{layer_id}': mounts must be a non-empty list")

    mounts: Dict[str, str] = {}
    for entry in raw_mounts:
        if not isinstance(entry, dict):
            raise AssetLayerError(f"layer '{layer_id}': each mount must be an object")
        prefix = entry.get("prefix")
        if not isinstance(prefix, str) or not _IDENT_RE.match(prefix):
            raise AssetLayerError(
                f"layer '{layer_id}': mount prefix {prefix!r} must match ^[a-z0-9][a-z0-9_-]*$"
            )
        if prefix in mounts:
            raise AssetLayerError(f"layer '{layer_id}': duplicate mount prefix '{prefix}'")
        norm_dir = _validate_rel_dir(layer_id, "mount dir", entry.get("dir"))
        mounts[prefix] = norm_dir

    source_dir: Optional[str] = None
    if raw_data.get("source_dir") is not None:
        source_dir = _validate_rel_dir(layer_id, "source_dir", raw_data["source_dir"])

    raw_parents = raw_data.get("parents", [])
    if not isinstance(raw_parents, list):
        raise AssetLayerError(f"layer '{layer_id}': parents must be a list")
    parents: List[str] = []
    for p in raw_parents:
        if (
            not isinstance(p, str)
            or not p
            or "\x00" in p
            or ":" in p
            or p.startswith("/")
            or p.startswith("\\")
        ):
            raise AssetLayerError(
                f"layer '{layer_id}': parent path {p!r} must be a non-empty relative path without ':' or NUL"
            )
        parents.append(p)

    raw_overrides = raw_data.get("allowed_overrides", [])
    if not isinstance(raw_overrides, list):
        raise AssetLayerError(f"layer '{layer_id}': allowed_overrides must be a list")
    allowed_overrides: List[str] = []
    for ovr in raw_overrides:
        if not isinstance(ovr, str):
            raise AssetLayerError(f"layer '{layer_id}': allowed_overrides entries must be strings")
        if ovr.startswith("/") or ovr.startswith("\\"):
            raise AssetLayerError(
                f"layer '{layer_id}': allowed_overrides entry '{ovr}' must not start with '/'"
            )
        norm = _normalize_logical_path(ovr)
        first = norm.split("/", 1)[0]
        if first not in mounts:
            raise AssetLayerError(
                f"layer '{layer_id}': allowed_overrides entry '{ovr}' uses unowned prefix '{first}'"
            )
        allowed_overrides.append(norm)

    return AssetLayer(
        layer_id=layer_id,
        kind=kind,
        root=root.resolve(),
        mounts=mounts,
        source_dir=source_dir,
        parents=tuple(parents),
        allowed_overrides=tuple(allowed_overrides),
    )


def find_layer_root(start: Path | str) -> Path:
    """Walks upward from `start` to find the nearest directory containing `asset_layer.json`."""
    p = Path(start).resolve()
    base = p if p.is_dir() else p.parent
    for candidate in (base, *base.parents):
        if (candidate / ASSET_LAYER_FILE_NAME).is_file():
            return candidate
    raise AssetLayerError(f"no {ASSET_LAYER_FILE_NAME} found at or above '{p}'")


def load_layer(root: Path | str) -> AssetLayer:
    """Loads and validates a single `asset_layer.json` at `root`."""
    root_path = Path(root).resolve()
    manifest_path = root_path / ASSET_LAYER_FILE_NAME
    if not manifest_path.is_file():
        raise AssetLayerError(f"asset layer manifest not found: '{manifest_path}'")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetLayerError(f"failed to read manifest '{manifest_path}': {exc}") from exc
    return _validate_and_build(data, root_path)


def load_layer_stack(root: Path | str) -> List[AssetLayer]:
    """Resolves a priority-ordered layer stack (`index 0` wins over parents)."""
    active: set[Path] = set()
    visited: set[Path] = set()
    seen_ids: set[str] = set()
    out: List[AssetLayer] = []

    def _dfs(cur_root: Path, depth: int, child: Optional[AssetLayer]) -> None:
        if depth > MAX_LAYER_DEPTH:
            raise AssetLayerError(f"asset layer parent chain exceeded max depth {MAX_LAYER_DEPTH}")
        canon = cur_root.resolve()
        manifest_path = canon / ASSET_LAYER_FILE_NAME
        if not manifest_path.is_file():
            raise AssetLayerError(f"asset layer manifest not found: '{manifest_path}'")
        if canon in active:
            raise AssetLayerError(f"asset layer parent cycle detected at '{canon}'")
        if canon in visited:
            return
        layer = load_layer(canon)
        if child is not None and child.kind == "engine" and layer.kind == "game":
            raise AssetLayerError(
                f"engine layer '{child.layer_id}' cannot inherit from game layer '{layer.layer_id}'"
            )
        if layer.layer_id in seen_ids:
            raise AssetLayerError(f"duplicate asset layer_id '{layer.layer_id}'")
        seen_ids.add(layer.layer_id)
        active.add(canon)
        out.append(layer)
        for parent_rel in layer.parents:
            _dfs(canon / parent_rel, depth + 1, layer)
        active.remove(canon)
        visited.add(canon)

    _dfs(Path(root), 0, None)
    return out


class LayerExportContext:
    """Confines Blender exports to the owning asset layer while resolving parent references."""

    def __init__(self, stack: List[AssetLayer]) -> None:
        if not stack:
            raise AssetLayerError("layer stack must not be empty")
        self.stack: List[AssetLayer] = stack
        self.layer: AssetLayer = stack[0]

    @classmethod
    def from_path(cls, start: Path | str) -> "LayerExportContext":
        root = find_layer_root(start)
        return cls(load_layer_stack(root))

    def mount_dir(self, prefix: str) -> Path:
        return self.layer.mount_dir(prefix)

    def export_path(self, logical: str) -> str:
        """Validates `logical` against this owning layer's mounts and returns an absolute path."""
        if logical.startswith("/") or logical.startswith("\\"):
            raise AssetLayerError(f"export path '{logical}' must be a relative logical path")
        norm = _normalize_logical_path(logical)
        if "/" not in norm:
            raise AssetLayerError(
                f"export path '{logical}' must include a mount prefix and relative file path"
            )
        prefix, rel = norm.split("/", 1)
        mount_root = self.layer.mount_dir(prefix)
        target = (mount_root / rel).resolve()
        try:
            target.relative_to(mount_root)
        except ValueError as exc:
            raise AssetLayerError(
                f"export path '{logical}' escapes mount root '{mount_root}'"
            ) from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(target)

    def resolve(self, logical: str) -> Optional[Tuple[str, Path]]:
        """Resolves `logical` across the full stack in priority order."""
        if logical.startswith("/") or logical.startswith("\\"):
            raise AssetLayerError(f"logical path '{logical}' must be relative")
        norm = _normalize_logical_path(logical)
        if "/" not in norm:
            return None
        prefix, rel = norm.split("/", 1)
        for layer in self.stack:
            if prefix not in layer.mounts:
                continue
            mount_root = layer.mount_dir(prefix)
            candidate = (mount_root / rel).resolve()
            try:
                candidate.relative_to(mount_root)
            except ValueError:
                continue
            if candidate.is_file():
                return (layer.layer_id, candidate)
        return None

    def require(self, logical: str) -> str:
        """Asserts that `logical` resolves within the layer stack and returns the owning layer_id."""
        hit = self.resolve(logical)
        if hit is None:
            raise AssetLayerError(
                f"required logical asset '{logical}' not found in layer stack "
                f"{[l.layer_id for l in self.stack]}"
            )
        return hit[0]

    def logical_path(self, abs_path: Path | str) -> Tuple[str, str]:
        """Maps an absolute filesystem path back to `(layer_id, logical_path)`."""
        canon = Path(abs_path).resolve()
        for layer in self.stack:
            for prefix in layer.mounts:
                mount_root = layer.mount_dir(prefix)
                try:
                    rel = canon.relative_to(mount_root)
                except ValueError:
                    continue
                rel_posix = rel.as_posix()
                if rel_posix and rel_posix != ".":
                    return (layer.layer_id, f"{prefix}/{rel_posix}")
        raise AssetLayerError(
            f"path '{canon}' does not belong to any mount in layer stack "
            f"{[l.layer_id for l in self.stack]}"
        )
