"""Pure-Python headless 2x2 4-view turnaround PNG renderer for `GLTF_SEPARATE` meshes.

Zero Rust / Vulkan / OpenGL / X11 dependency: works identically for Rust, Haskell, and Zig
engines as the default `mesh.ingest_raw` preview backend. Renders Front (0°), Right (90°),
Back (180°), and Left (270°) orthographic shaded views alongside a 1.75m human silhouette.
"""

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _encode_png_rgba(rgba: bytearray, width: int, height: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        start = y * stride
        raw.extend(rgba[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def _load_gltf_triangles(gltf_path: str) -> Tuple[List[Tuple[float, float, float]], List[Tuple[int, int, int]]]:
    p = Path(gltf_path).resolve()
    doc = json.loads(p.read_text(encoding="utf-8"))
    buffers: List[bytes] = []
    for buf in doc.get("buffers", []):
        uri = buf.get("uri", "")
        buffers.append((p.parent / uri).read_bytes())

    def read_accessor(acc_idx: int) -> Tuple[List[Any], int]:
        acc = doc["accessors"][acc_idx]
        bv = doc["bufferViews"][acc["bufferView"]]
        blob = buffers[bv["buffer"]]
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        count = acc["count"]
        comp = acc["componentType"]
        atype = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        fmt_ch, ch_sz = {5126: ("f", 4), 5123: ("H", 2), 5125: ("I", 4), 5121: ("B", 1)}[comp]
        item_sz = ncomp * ch_sz
        step = stride if stride > 0 else item_sz
        out = []
        for i in range(count):
            off = base + i * step
            vals = struct.unpack_from(f"<{ncomp}{fmt_ch}", blob, off)
            out.append(vals if ncomp > 1 else vals[0])
        return out, comp

    all_verts: List[Tuple[float, float, float]] = []
    all_tris: List[Tuple[int, int, int]] = []
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            verts, _ = read_accessor(pos_idx)
            v_off = len(all_verts)
            all_verts.extend([(float(v[0]), float(v[1]), float(v[2])) for v in verts])
            if "indices" in prim:
                idxs, _ = read_accessor(prim["indices"])
                for i in range(0, len(idxs) - 2, 3):
                    all_tris.append((v_off + int(idxs[i]), v_off + int(idxs[i + 1]), v_off + int(idxs[i + 2])))
            else:
                for i in range(0, len(verts) - 2, 3):
                    all_tris.append((v_off + i, v_off + i + 1, v_off + i + 2))
    return all_verts, all_tris


def _draw_silhouette_box(
    rgba: bytearray, w: int, h: int, ox: int, oy: int, pw: int, ph: int, cx_px: float, base_y_px: float, px_per_m: float
) -> None:
    """Draws a crisp translucent 1.75m humanoid reference silhouette."""
    parts = [
        (-0.18, 0.0, 0.18, 0.85),   # legs
        (-0.24, 0.85, 0.24, 1.46),  # torso
        (-0.12, 1.48, 0.12, 1.75),  # head (exact 1.75m mark)
    ]
    for x0m, y0m, x1m, y1m in parts:
        x0 = max(ox, int(cx_px + x0m * px_per_m))
        x1 = min(ox + pw - 1, int(cx_px + x1m * px_per_m))
        y0 = max(oy, int(base_y_px - y1m * px_per_m))
        y1 = min(oy + ph - 1, int(base_y_px - y0m * px_per_m))
        for py in range(y0, y1 + 1):
            for px in range(x0, x1 + 1):
                idx = (py * w + px) * 4
                rgba[idx] = int(rgba[idx] * 0.55 + 90 * 0.45)
                rgba[idx + 1] = int(rgba[idx + 1] * 0.55 + 160 * 0.45)
                rgba[idx + 2] = int(rgba[idx + 2] * 0.55 + 235 * 0.45)


def render_turnaround_sheet_from_gltf(
    gltf_path: str, out_sheet_png: str, target_height_m: float = 1.75
) -> Dict[str, Any]:
    verts, tris = _load_gltf_triangles(gltf_path)
    if not verts or not tris:
        raise ValueError(f"No renderable triangles in {gltf_path}")

    pw, ph = 400, 240
    w, h = pw * 2, ph * 2
    rgba = bytearray([22, 27, 36, 255] * (w * h))

    ys = [v[1] for v in verts]
    min_y, max_y = min(ys), max(ys)
    max_h = max(max_y - min_y, target_height_m, 0.5)
    px_per_m = (ph * 0.72) / max_h
    base_y_rel = ph * 0.86

    # Light direction in view space (upper-right-front)
    lx, ly, lz = 0.45, 0.65, 0.61
    l_len = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / l_len, ly / l_len, lz / l_len

    views = [(0, 0, 0.0), (1, 0, math.pi * 0.5), (0, 1, math.pi), (1, 1, math.pi * 1.5)]
    for col, row, yaw in views:
        ox, oy = col * pw, row * ph
        zbuf = [-1e9] * (pw * ph)
        c, s = math.cos(yaw), math.sin(yaw)

        # Horizontal meter grid line at y = 0 and y = 1.75m
        for gy_m, col_rgb in [(0.0, (70, 82, 102)), (1.75, (92, 130, 180))]:
            gy = int(oy + base_y_rel - gy_m * px_per_m)
            if oy <= gy < oy + ph:
                for px in range(ox + 12, ox + pw - 12):
                    idx = (gy * w + px) * 4
                    rgba[idx], rgba[idx + 1], rgba[idx + 2] = col_rgb

        # Draw 1.75m reference silhouette slightly left of asset center
        _draw_silhouette_box(rgba, w, h, ox, oy, pw, ph, ox + pw * 0.25, oy + base_y_rel, px_per_m)

        # Rasterize rotated glTF triangles with flat Lambert shading
        cx_obj = ox + pw * 0.62
        rot_verts = [(vx * c + vz * s, vy - min_y, -vx * s + vz * c) for vx, vy, vz in verts]
        for i0, i1, i2 in tris:
            v0, v1, v2 = rot_verts[i0], rot_verts[i1], rot_verts[i2]
            e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
            e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
            shade = 0.32
            if nlen > 1e-8:
                shade = 0.28 + 0.72 * max(0.0, abs((nx * lx + ny * ly + nz * lz) / nlen))

            sx0, sy0 = cx_obj + v0[0] * px_per_m, oy + base_y_rel - v0[1] * px_per_m
            sx1, sy1 = cx_obj + v1[0] * px_per_m, oy + base_y_rel - v1[1] * px_per_m
            sx2, sy2 = cx_obj + v2[0] * px_per_m, oy + base_y_rel - v2[1] * px_per_m
            area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0)
            if abs(area) < 0.05:
                continue
            bx0 = max(ox, int(min(sx0, sx1, sx2)))
            bx1 = min(ox + pw - 1, int(max(sx0, sx1, sx2)) + 1)
            by0 = max(oy, int(min(sy0, sy1, sy2)))
            by1 = min(oy + ph - 1, int(max(sy0, sy1, sy2)) + 1)
            inv_area = 1.0 / area
            cr = min(255, int(232 * shade))
            cg = min(255, int(186 * shade))
            cb = min(255, int(74 * shade))
            for py in range(by0, by1 + 1):
                for px in range(bx0, bx1 + 1):
                    w0 = ((sx1 - px) * (sy2 - py) - (sx2 - px) * (sy1 - py)) * inv_area
                    w1 = ((sx2 - px) * (sy0 - py) - (sx0 - px) * (sy2 - py)) * inv_area
                    w2 = 1.0 - w0 - w1
                    if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
                        zv = w0 * v0[2] + w1 * v1[2] + w2 * v2[2]
                        zi = (py - oy) * pw + (px - ox)
                        if zv > zbuf[zi]:
                            zbuf[zi] = zv
                            idx = (py * w + px) * 4
                            rgba[idx], rgba[idx + 1], rgba[idx + 2] = cr, cg, cb

    # Crisp panel divider lines
    for px in range(w):
        idx = (ph * w + px) * 4
        rgba[idx], rgba[idx + 1], rgba[idx + 2] = 60, 74, 96
    for py in range(h):
        idx = (py * w + pw) * 4
        rgba[idx], rgba[idx + 1], rgba[idx + 2] = 60, 74, 96

    out_p = Path(out_sheet_png).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    png_bytes = _encode_png_rgba(rgba, w, h)
    out_p.write_bytes(png_bytes)
    return {
        "out_sheet_png": str(out_p),
        "width": w,
        "height": h,
        "bytes": len(png_bytes),
        "vertices": len(verts),
        "triangles": len(tris),
        "renderer": "pure_python_software_gltf",
    }
