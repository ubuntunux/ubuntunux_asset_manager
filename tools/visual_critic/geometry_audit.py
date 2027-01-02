"""Tier 1A — Deterministic 3D scene & heightfield geometry hard gate (spec v1).

Supports `asset_layer.json` child-first DFS VFS resolution (ADR-012),
`.hfield` terrain sampling with hole mask, `GLTF_SEPARATE` `.gltf`/`.bin`
AABB loading with Y-Up RH -> LH Z-negation, and configurable per-stage
thresholds for floating objects, population, lights, relief, kitbashing,
forbidden assets, foliage clustering (Clark-Evans R), and scenario guardrails.
"""

from __future__ import annotations

import base64
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_SKIP_FLOAT_CHECK_TOKENS = (
    "props/cube",
    "falling_platform",
    "vine",
    "creeper",
    "_shell",
    "_ceil",
    "cave_painting",
    "water",
    "landscape_",
    "ground_cover",
    "grass",
    "flower",
    "fern_part",
    "seaweed",
    "driftwood",
    "light_ring",
)

_GLTF_CACHE: dict[str, dict[str, Any] | None] = {}


def clear_gltf_cache() -> None:
    _GLTF_CACHE.clear()


# ---------------------------------------------------------------------------
# ADR-012 Asset Layer Resolver (child-first DFS)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerMount:
    prefix: str
    directory: Path
    layer_id: str


class AssetLayerResolver:
    """Resolves logical asset paths across `asset_layer.json` parent stacks."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.mounts: list[LayerMount] = []
        self._load_stack(self.project_root, visited=set(), depth=0)

    def _load_stack(self, root: Path, visited: set[str], depth: int) -> None:
        if depth > 8:
            return
        manifest_path = root / "asset_layer.json"
        if not manifest_path.is_file():
            if depth == 0:
                self.mounts.append(LayerMount(prefix="assets", directory=root / "assets", layer_id="root"))
                self.mounts.append(LayerMount(prefix="game_data", directory=root / "game_data", layer_id="root"))
            return
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        layer_id = str(data.get("layer_id", root.name))
        if layer_id in visited:
            return
        visited.add(layer_id)
        for m in data.get("mounts", []):
            prefix = str(m.get("prefix", "")).strip("/")
            rel_dir = str(m.get("dir", "")).strip("/")
            if prefix and rel_dir:
                self.mounts.append(
                    LayerMount(prefix=prefix, directory=(root / rel_dir).resolve(), layer_id=layer_id)
                )
        for parent_rel in data.get("parents", []):
            parent_root = (root / str(parent_rel)).resolve()
            if parent_root.is_dir():
                self._load_stack(parent_root, visited, depth + 1)

    def resolve(self, logical_path: str) -> Path | None:
        norm = logical_path.replace("\\", "/").lstrip("/")
        if not norm:
            return None
        for m in self.mounts:
            if norm == m.prefix or norm.startswith(m.prefix + "/"):
                rel = norm[len(m.prefix) :].lstrip("/")
                cand = (m.directory / rel) if rel else m.directory
                if cand.is_file():
                    return cand
        direct = self.project_root / norm
        if direct.is_file():
            return direct
        return None


# ---------------------------------------------------------------------------
# Heightfield (.hfield spec v1)
# ---------------------------------------------------------------------------


@dataclass
class HeightFieldData:
    width: int
    height: int
    cell_size_m: float
    origin_xz: tuple[float, float]
    heights: np.ndarray  # shape (height, width), float32
    hole_mask: np.ndarray  # shape (height, width), bool

    @property
    def hole_count(self) -> int:
        return int(np.count_nonzero(self.hole_mask))

    @property
    def valid_heights(self) -> np.ndarray:
        vals = self.heights[~self.hole_mask]
        return vals if vals.size > 0 else self.heights.ravel()

    @property
    def y_range(self) -> list[float]:
        v = self.valid_heights
        return [round(float(v.min()), 3), round(float(v.max()), 3)]

    @property
    def terrain_relief_m(self) -> float:
        v = self.valid_heights
        if v.size == 0:
            return 0.0
        return float(np.percentile(v, 95) - np.percentile(v, 5))

    def sample_height(self, x: float, z: float) -> float | None:
        ox, oz = self.origin_xz
        fx = (x - ox) / max(self.cell_size_m, 1e-6)
        fz = (z - oz) / max(self.cell_size_m, 1e-6)
        if fx < 0.0 or fz < 0.0 or fx > self.width - 1 or fz > self.height - 1:
            return None
        x0 = min(int(math.floor(fx)), self.width - 2)
        z0 = min(int(math.floor(fz)), self.height - 2)
        tx = fx - x0
        tz = fz - z0
        if (
            self.hole_mask[z0, x0]
            or self.hole_mask[z0, x0 + 1]
            or self.hole_mask[z0 + 1, x0]
            or self.hole_mask[z0 + 1, x0 + 1]
        ):
            return None
        h00 = float(self.heights[z0, x0])
        h10 = float(self.heights[z0, x0 + 1])
        h01 = float(self.heights[z0 + 1, x0])
        h11 = float(self.heights[z0 + 1, x0 + 1])
        h0 = h00 * (1.0 - tx) + h10 * tx
        h1 = h01 * (1.0 - tx) + h11 * tx
        return h0 * (1.0 - tz) + h1 * tz


def load_hfield(path: Path) -> HeightFieldData | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        w = int(data["width"])
        h = int(data["height"])
        cell = float(data["cell_size_m"])
        ox, oz = data.get("origin_xz", [-(w - 1) * cell * 0.5, -(h - 1) * cell * 0.5])
        raw_h = data.get("heights", [])
        if len(raw_h) != w * h or w < 2 or h < 2:
            return None
        heights = np.array(raw_h, dtype=np.float32).reshape((h, w))
        raw_holes = data.get("hole_mask")
        if isinstance(raw_holes, list) and len(raw_holes) == w * h:
            hole_mask = np.array(raw_holes, dtype=bool).reshape((h, w))
        else:
            hole_mask = np.zeros((h, w), dtype=bool)
        return HeightFieldData(
            width=w,
            height=h,
            cell_size_m=cell,
            origin_xz=(float(ox), float(oz)),
            heights=heights,
            hole_mask=hole_mask,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# glTF bounds loading (Y_UP RH -> Y_UP LH: negate world Z)
# ---------------------------------------------------------------------------


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[0, 1] = 2.0 * (x * y - z * w)
    m[0, 2] = 2.0 * (x * z + y * w)
    m[1, 0] = 2.0 * (x * y + z * w)
    m[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[1, 2] = 2.0 * (y * z - x * w)
    m[2, 0] = 2.0 * (x * z - y * w)
    m[2, 1] = 2.0 * (y * z + x * w)
    m[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def _node_local_mat4(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    t = node.get("translation", [0.0, 0.0, 0.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    mat_t = np.eye(4, dtype=np.float64)
    mat_t[0, 3], mat_t[1, 3], mat_t[2, 3] = t[0], t[1], t[2]
    mat_r = _quat_to_mat4(r)
    mat_s = np.diag([s[0], s[1], s[2], 1.0])
    return mat_t @ mat_r @ mat_s


def _compute_mesh_node_mat4(gltf: dict[str, Any], target_mesh_idx: int) -> np.ndarray:
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    root_indices = scenes[0].get("nodes", list(range(len(nodes)))) if scenes else list(range(len(nodes)))

    def dfs(idx: int, parent: np.ndarray) -> np.ndarray | None:
        if idx < 0 or idx >= len(nodes):
            return None
        node = nodes[idx]
        cur = parent @ _node_local_mat4(node)
        if node.get("mesh") == target_mesh_idx:
            return cur
        for child in node.get("children", []):
            found = dfs(child, cur)
            if found is not None:
                return found
        return None

    for r_idx in root_indices:
        found = dfs(r_idx, np.eye(4, dtype=np.float64))
        if found is not None:
            return found
    return np.eye(4, dtype=np.float64)


def _read_gltf_buffer(gltf: dict[str, Any], gltf_path: Path, buf_idx: int) -> bytes:
    buf = gltf["buffers"][buf_idx]
    uri = buf.get("uri", "")
    if uri.startswith("data:"):
        _, b64 = uri.split(",", 1)
        return base64.b64decode(b64)
    return (gltf_path.parent / uri).read_bytes()


def load_gltf_bounds(gltf_path: Path, load_vertices: bool = False) -> dict[str, Any] | None:
    cache_key = f"{gltf_path.resolve()}:{int(load_vertices)}"
    if cache_key in _GLTF_CACHE:
        return _GLTF_CACHE[cache_key]
    if not gltf_path.is_file():
        _GLTF_CACHE[cache_key] = None
        return None

    try:
        gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
        meshes = gltf.get("meshes", [])
        if not meshes:
            _GLTF_CACHE[cache_key] = None
            return None

        all_min: list[np.ndarray] = []
        all_max: list[np.ndarray] = []
        verts_chunks: list[np.ndarray] = []
        total_verts = 0
        flip_z = np.diag([1.0, 1.0, -1.0, 1.0])

        for m_idx, mesh in enumerate(meshes):
            engine_mat = flip_z @ _compute_mesh_node_mat4(gltf, m_idx)
            for prim in mesh.get("primitives", []):
                pos_acc_idx = prim.get("attributes", {}).get("POSITION")
                if pos_acc_idx is None:
                    continue
                acc = gltf["accessors"][pos_acc_idx]
                count = int(acc.get("count", 0))
                total_verts += count
                if (load_vertices or ("min" not in acc or "max" not in acc)) and count > 0:
                    bv = gltf["bufferViews"][acc["bufferView"]]
                    raw = _read_gltf_buffer(gltf, gltf_path, bv.get("buffer", 0))
                    byte_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
                    stride = int(bv.get("byteStride", 0)) or 12
                    if stride == 12:
                        arr = np.frombuffer(raw, dtype="<f4", count=count * 3, offset=byte_offset).reshape((count, 3))
                    else:
                        arr = np.empty((count, 3), dtype=np.float32)
                        for i in range(count):
                            arr[i] = struct.unpack_from("<3f", raw, byte_offset + i * stride)
                    homo = np.hstack([arr.astype(np.float64), np.ones((count, 1), dtype=np.float64)])
                    transformed = (engine_mat @ homo.T).T[:, :3]
                    if load_vertices:
                        verts_chunks.append(transformed.astype(np.float32))
                    all_min.append(transformed.min(axis=0))
                    all_max.append(transformed.max(axis=0))
                elif "min" in acc and "max" in acc:
                    mn = acc["min"]
                    mx = acc["max"]
                    corners = np.array(
                        [[x, y, z, 1.0] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
                        dtype=np.float64,
                    )
                    transformed = (engine_mat @ corners.T).T[:, :3]
                    all_min.append(transformed.min(axis=0))
                    all_max.append(transformed.max(axis=0))

        if not all_min:
            _GLTF_CACHE[cache_key] = None
            return None

        info: dict[str, Any] = {
            "min": np.min(all_min, axis=0).astype(np.float32),
            "max": np.max(all_max, axis=0).astype(np.float32),
            "vert_count": total_verts,
        }
        if load_vertices and verts_chunks:
            info["vertices"] = np.vstack(verts_chunks)
        _GLTF_CACHE[cache_key] = info
        return info
    except Exception:
        _GLTF_CACHE[cache_key] = None
        return None


def _euler_to_mat3(rot: list[float]) -> np.ndarray:
    rx, ry, rz = rot[0], rot[1], rot[2]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return my @ mx @ mz


def _transformed_bbox(
    local_min: np.ndarray,
    local_max: np.ndarray,
    pos: list[float],
    rot: list[float],
    scale: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array(
        [[x, y, z] for x in (local_min[0], local_max[0]) for y in (local_min[1], local_max[1]) for z in (local_min[2], local_max[2])],
        dtype=np.float64,
    )
    scaled = corners * np.array(scale, dtype=np.float64)
    rotated = (_euler_to_mat3(rot) @ scaled.T).T
    world = rotated + np.array(pos, dtype=np.float64)
    return world.min(axis=0).astype(np.float32), world.max(axis=0).astype(np.float32)


def _parse_transform(raw: Any) -> tuple[list[float], list[float], list[float]] | None:
    if isinstance(raw, list) and len(raw) == 3:
        return [float(raw[0]), float(raw[1]), float(raw[2])], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    if isinstance(raw, dict):
        pos = raw.get("position")
        if isinstance(pos, list) and len(pos) == 3:
            rot = raw.get("rotation", [0.0, 0.0, 0.0])
            scale = raw.get("scale", [1.0, 1.0, 1.0])
            return (
                [float(pos[0]), float(pos[1]), float(pos[2])],
                [float(rot[0]), float(rot[1]), float(rot[2])],
                [float(scale[0]), float(scale[1]), float(scale[2])],
            )
    return None


def _iter_scene_entries(data: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    entries: list[tuple[str, str, dict[str, Any]]] = []
    for actor in data.get("actors", []) or []:
        if isinstance(actor, dict):
            entries.append(("actor", str(actor.get("id", "actor")), actor))
    for key in ("static_objects", "props"):
        raw = data.get(key)
        if isinstance(raw, list):
            for idx, item in enumerate(raw):
                if isinstance(item, dict):
                    entries.append((key[:-1], str(item.get("id", f"{key}_{idx}")), item))
        elif isinstance(raw, dict):
            for name, item in raw.items():
                if isinstance(item, dict):
                    entries.append((key[:-1], str(name), item))
    return entries


# ---------------------------------------------------------------------------
# Tier 1A Audit Entry Point
# ---------------------------------------------------------------------------


def audit_scene_geometry(
    project_root: Path,
    stage_cfg: dict[str, Any],
    default_thresholds: dict[str, Any],
) -> dict[str, Any]:
    thresholds = {**default_thresholds, **stage_cfg.get("thresholds", {})}
    resolver = AssetLayerResolver(project_root)
    scene_rel = stage_cfg["scene_path"]
    scene_path = resolver.resolve(scene_rel)

    if scene_path is None:
        return {
            "pass": False,
            "defects": [f"MISSING_SCENE_FILE({scene_rel})"],
            "scene_path": scene_rel,
            "dummy_placeholder": False,
            "has_hfield": False,
            "hfield_grid_dims": None,
            "hfield_cell_size_m": None,
            "terrain_relief_m": 0.0,
            "hfield_hole_count": 0,
            "actor_count": 0,
            "prop_count": 0,
            "light_count": 0,
            "missing_asset_refs": [scene_rel],
            "floating_objects": [],
            "kitbash_modules": 0,
            "unique_kitbash_types": 0,
            "forbidden_asset_hits": [],
            "foliage_clark_evans_r": None,
        }

    data = json.loads(scene_path.read_text(encoding="utf-8"))
    dummy_placeholder = bool(data.get("dummy_placeholder", False))
    lights = data.get("lights", []) or []
    light_count = len(lights)

    # Heightfield
    hfield_rel = data.get("hfield_path")
    hf: HeightFieldData | None = None
    missing_asset_refs: list[str] = []
    if hfield_rel:
        hf_path = resolver.resolve(str(hfield_rel))
        if hf_path is None:
            missing_asset_refs.append(str(hfield_rel))
        else:
            hf = load_hfield(hf_path)
            if hf is None:
                missing_asset_refs.append(f"{hfield_rel} (invalid)")

    skip_tokens = tuple(t.lower() for t in thresholds.get("skip_float_check_tokens", DEFAULT_SKIP_FLOAT_CHECK_TOKENS))
    kitbash_tokens = tuple(t.lower() for t in stage_cfg.get("kitbash_tokens", thresholds.get("kitbash_tokens", ())))
    forbid_tokens = tuple(t.lower() for t in stage_cfg.get("forbid_tokens", thresholds.get("forbid_tokens", ())))
    foliage_tokens = tuple(t.lower() for t in stage_cfg.get("foliage_tokens", thresholds.get("foliage_tokens", ())))
    gap_tol = float(thresholds.get("floating_gap_tolerance_m", 0.25))

    entries = _iter_scene_entries(data)
    actor_count = 0
    prop_count = 0
    floating_defects: list[dict[str, Any]] = []
    kitbash_modules = 0
    unique_kitbash_types: set[str] = set()
    forbidden_asset_hits: list[str] = []
    foliage_xz: list[list[float]] = []
    actor_positions_xz: dict[str, tuple[float, float]] = {}

    for kind, ent_id, item in entries:
        if kind == "actor":
            actor_count += 1
        else:
            prop_count += 1

        mesh_ref = item.get("mesh_path") or item.get("mesh") or ""
        mat_ref = item.get("material_path") or item.get("material") or ""
        ref_low = f"{ent_id} {mesh_ref} {mat_ref}".lower()

        if mesh_ref:
            mesh_path = resolver.resolve(str(mesh_ref))
            if mesh_path is None:
                missing_asset_refs.append(str(mesh_ref))
        else:
            mesh_path = None

        if mat_ref and resolver.resolve(str(mat_ref)) is None:
            missing_asset_refs.append(str(mat_ref))

        if kitbash_tokens and any(tok in ref_low for tok in kitbash_tokens):
            kitbash_modules += 1
            unique_kitbash_types.add(str(mesh_ref or ent_id))

        if forbid_tokens and any(tok in ref_low for tok in forbid_tokens):
            forbidden_asset_hits.append(f"{ent_id} ({mesh_ref})")

        tf = _parse_transform(item.get("transform"))
        if tf is not None:
            pos, rot, scale = tf
            actor_positions_xz[ent_id] = (pos[0], pos[2])
            if foliage_tokens and any(tok in ref_low for tok in foliage_tokens):
                foliage_xz.append([pos[0], pos[2]])

            if (
                hf is not None
                and mesh_path is not None
                and mesh_path.suffix.lower() == ".gltf"
                and not any(tok in ref_low for tok in skip_tokens)
            ):
                bounds = load_gltf_bounds(mesh_path, load_vertices=False)
                if bounds is not None:
                    wmin, _wmax = _transformed_bbox(bounds["min"], bounds["max"], pos, rot, scale)
                    ground_y = hf.sample_height(pos[0], pos[2])
                    if ground_y is not None:
                        gap = float(wmin[1] - ground_y)
                        if gap > gap_tol:
                            floating_defects.append(
                                {
                                    "kind": kind,
                                    "name": ent_id,
                                    "mesh": str(mesh_ref),
                                    "pos": [round(c, 2) for c in pos],
                                    "ground_y": round(ground_y, 2),
                                    "gap_m": round(gap, 2),
                                }
                            )

    # Foliage spatial clustering (Clark-Evans R)
    clark_evans_r: float | None = None
    if len(foliage_xz) >= 10:
        pts_arr = np.array(foliage_xz, dtype=np.float64)
        tree = cKDTree(pts_arr)
        dists, _ = tree.query(pts_arr, k=2)
        mean_nn = float(np.mean(dists[:, 1]))
        area = float(
            max((pts_arr[:, 0].max() - pts_arr[:, 0].min()) * (pts_arr[:, 1].max() - pts_arr[:, 1].min()), 1.0)
        )
        expected_nn = 0.5 / math.sqrt(len(pts_arr) / area)
        clark_evans_r = round(mean_nn / max(expected_nn, 1e-4), 3)

    # Scenario coordinate guardrails
    guardrail_defects: list[str] = []
    guard = stage_cfg.get("scenario_guardrails")
    if isinstance(guard, dict):
        tol = float(guard.get("tolerance_m", 2.0))
        targets = guard.get("actors", {})
        if isinstance(targets, dict):
            for name, xz in targets.items():
                if name not in actor_positions_xz:
                    guardrail_defects.append(f"missing required actor '{name}'")
                else:
                    px, pz = actor_positions_xz[name]
                    d = math.hypot(px - float(xz[0]), pz - float(xz[1]))
                    if d > tol:
                        guardrail_defects.append(f"'{name}' drifted {d:.2f}m from ({xz[0]}, {xz[1]})")

    # Evaluate hard gate failures
    defects: list[str] = []
    if thresholds.get("forbid_dummy_placeholder", False) and dummy_placeholder:
        defects.append("DUMMY_PLACEHOLDER_SCENE")
    if thresholds.get("require_hfield", False) and hf is None:
        defects.append("MISSING_HFIELD")
    max_cell = thresholds.get("max_hfield_cell_size_m")
    if hf is not None and max_cell is not None and hf.cell_size_m > float(max_cell):
        defects.append(f"COARSE_HFIELD_GRID({hf.cell_size_m:.2f}m>{float(max_cell):.1f}m)")
    min_relief = float(thresholds.get("min_terrain_relief_m", 0.0))
    relief = hf.terrain_relief_m if hf is not None else 0.0
    if hf is not None and relief < min_relief:
        defects.append(f"FLAT_TERRAIN_RELIEF({relief:.2f}m<{min_relief:.1f}m)")
    if missing_asset_refs:
        defects.append(f"MISSING_ASSET_REFS({len(missing_asset_refs)})")
    if len(floating_defects) > int(thresholds.get("max_floating_objects", 0)):
        defects.append(f"FLOATING_OBJECTS({len(floating_defects)})")
    min_actors = int(thresholds.get("min_actors", 0))
    if actor_count < min_actors:
        defects.append(f"LOW_SCENE_POPULATION({actor_count}<{min_actors})")
    if thresholds.get("require_lights", False) and light_count == 0:
        defects.append("MISSING_SCENE_LIGHTS")
    min_kitbash = int(thresholds.get("min_kitbash_modules", 0))
    if min_kitbash > 0 and kitbash_modules < min_kitbash:
        defects.append(f"LOW_KITBASH_MODULES({kitbash_modules}<{min_kitbash})")
    if forbidden_asset_hits:
        defects.append(f"FORBIDDEN_ASSETS({len(forbidden_asset_hits)})")
    for gd in guardrail_defects:
        defects.append(f"GUARDRAIL:{gd}")

    return {
        "pass": len(defects) == 0,
        "defects": defects,
        "scene_path": scene_rel,
        "dummy_placeholder": dummy_placeholder,
        "has_hfield": hf is not None,
        "hfield_grid_dims": [hf.width, hf.height] if hf is not None else None,
        "hfield_cell_size_m": round(hf.cell_size_m, 3) if hf is not None else None,
        "hfield_y_range": hf.y_range if hf is not None else None,
        "terrain_relief_m": round(relief, 2),
        "hfield_hole_count": hf.hole_count if hf is not None else 0,
        "actor_count": actor_count,
        "prop_count": prop_count,
        "light_count": light_count,
        "missing_asset_refs": missing_asset_refs,
        "floating_objects": floating_defects,
        "kitbash_modules": kitbash_modules,
        "unique_kitbash_types": len(unique_kitbash_types),
        "forbidden_asset_hits": forbidden_asset_hits,
        "foliage_clark_evans_r": clark_evans_r,
    }
