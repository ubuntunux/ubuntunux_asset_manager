#!/usr/bin/env python3
"""Convert StoneAge custom `.texture` binaries (2D/3D/2DArray/Cube) to uncompressed DX10 `.dds`."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
import sys
import tempfile

# Vulkan VkImageViewType values used by StoneAge `.texture` headers.
VK_IMAGE_VIEW_TYPE_1D = 0
VK_IMAGE_VIEW_TYPE_2D = 1
VK_IMAGE_VIEW_TYPE_3D = 2
VK_IMAGE_VIEW_TYPE_CUBE = 3
VK_IMAGE_VIEW_TYPE_1D_ARRAY = 4
VK_IMAGE_VIEW_TYPE_2D_ARRAY = 5
VK_IMAGE_VIEW_TYPE_CUBE_ARRAY = 6

# Vulkan VkFormat -> (DXGI_FORMAT, bytes_per_pixel, label)
VK_TO_DXGI: dict[int, tuple[int, int, str]] = {
    9: (61, 1, "R8_UNORM"),
    37: (28, 4, "R8G8B8A8_UNORM"),
    43: (29, 4, "R8G8B8A8_SRGB"),
    76: (49, 4, "R8G8_UNORM"),
    97: (10, 8, "R16G16B16A16_SFLOAT"),
    100: (41, 4, "R32_SFLOAT"),
    103: (16, 8, "R32G32_SFLOAT"),
    109: (2, 16, "R32G32B32A32_SFLOAT"),
}

# DDS header constants (Microsoft DirectDraw Surface specification).
DDS_MAGIC = b"DDS "
DDSD_CAPS = 0x1
DDSD_HEIGHT = 0x2
DDSD_WIDTH = 0x4
DDSD_PITCH = 0x8
DDSD_PIXELFORMAT = 0x1000
DDSD_DEPTH = 0x800000

DDPF_FOURCC = 0x4

DDSCAPS_TEXTURE = 0x1000
DDSCAPS_COMPLEX = 0x8

DDSCAPS2_CUBEMAP = 0x200
DDSCAPS2_CUBEMAP_ALLFACES = 0xFC00
DDSCAPS2_VOLUME = 0x200000

D3D10_RESOURCE_DIMENSION_TEXTURE1D = 2
D3D10_RESOURCE_DIMENSION_TEXTURE2D = 3
D3D10_RESOURCE_DIMENSION_TEXTURE3D = 4
DDS_RESOURCE_MISC_TEXTURECUBE = 0x4

TEXTURE_HEADER_STRUCT = struct.Struct("<10i")
DDS_HEADER_SIZE = 124
DDS_PF_SIZE = 32
DX10_HEADER_SIZE = 20
DDS_TOTAL_HEADER_SIZE = 4 + DDS_HEADER_SIZE + DX10_HEADER_SIZE  # 148 bytes


@dataclass(frozen=True)
class TextureHeader:
    view_type: int
    width: int
    height: int
    depth: int
    vk_format: int
    enable_mipmap: int
    min_filter: int
    mag_filter: int
    wrap: int
    data_bytes: int


def parse_texture_bytes(raw: bytes, source_name: str = "<memory>") -> tuple[TextureHeader, bytes]:
    if len(raw) < TEXTURE_HEADER_STRUCT.size:
        raise ValueError(f"{source_name}: file too short ({len(raw)} bytes < 40)")
    vals = TEXTURE_HEADER_STRUCT.unpack_from(raw, 0)
    hdr = TextureHeader(*vals)
    payload = raw[TEXTURE_HEADER_STRUCT.size :]
    if hdr.width <= 0 or hdr.height <= 0 or hdr.depth <= 0:
        raise ValueError(f"{source_name}: invalid dimensions {hdr.width}x{hdr.height}x{hdr.depth}")
    if hdr.data_bytes != len(payload):
        raise ValueError(
            f"{source_name}: header data_bytes ({hdr.data_bytes}) != actual payload ({len(payload)})"
        )
    if hdr.vk_format not in VK_TO_DXGI:
        raise ValueError(f"{source_name}: unsupported vk_format {hdr.vk_format}")
    _, bpp, _ = VK_TO_DXGI[hdr.vk_format]
    expected = hdr.width * hdr.height * hdr.depth * bpp
    if hdr.view_type == VK_IMAGE_VIEW_TYPE_CUBE and hdr.depth == 1:
        expected = hdr.width * hdr.height * 6 * bpp
    if expected != hdr.data_bytes:
        raise ValueError(
            f"{source_name}: expected {expected} bytes for {hdr.width}x{hdr.height}x{hdr.depth} "
            f"bpp={bpp}, got {hdr.data_bytes}"
        )
    return hdr, payload


def build_dx10_dds_bytes(
    *,
    view_type: int,
    width: int,
    height: int,
    depth: int,
    dxgi_format: int,
    bytes_per_pixel: int,
    payload: bytes,
) -> bytes:
    """Encode raw uncompressed texels into a 148-byte DX10 DDS container."""
    pitch = width * bytes_per_pixel
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PITCH | DDSD_PIXELFORMAT
    caps = DDSCAPS_TEXTURE
    caps2 = 0
    misc_flag = 0
    array_size = 1
    resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE2D

    if view_type == VK_IMAGE_VIEW_TYPE_1D:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE1D
        dds_depth = 1
    elif view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE1D
        array_size = depth
        dds_depth = 1
        caps |= DDSCAPS_COMPLEX
    elif view_type == VK_IMAGE_VIEW_TYPE_2D:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE2D
        dds_depth = 1
    elif view_type == VK_IMAGE_VIEW_TYPE_3D:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE3D
        flags |= DDSD_DEPTH
        caps |= DDSCAPS_COMPLEX
        caps2 |= DDSCAPS2_VOLUME
        dds_depth = depth
    elif view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE2D
        caps |= DDSCAPS_COMPLEX
        array_size = depth
        dds_depth = 1
    elif view_type == VK_IMAGE_VIEW_TYPE_CUBE:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE2D
        caps |= DDSCAPS_COMPLEX
        caps2 |= DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALLFACES
        misc_flag = DDS_RESOURCE_MISC_TEXTURECUBE
        array_size = 1
        dds_depth = 1
    elif view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        resource_dim = D3D10_RESOURCE_DIMENSION_TEXTURE2D
        caps |= DDSCAPS_COMPLEX
        caps2 |= DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALLFACES
        misc_flag = DDS_RESOURCE_MISC_TEXTURECUBE
        array_size = max(1, depth // 6)
        dds_depth = 1
    else:
        raise ValueError(f"Unsupported view_type {view_type}")

    pixel_format = struct.pack(
        "<II4sIIIII",
        DDS_PF_SIZE,
        DDPF_FOURCC,
        b"DX10",
        0,
        0,
        0,
        0,
        0,
    )
    reserved1 = (0,) * 11
    dds_header = struct.pack(
        "<7I11I",
        DDS_HEADER_SIZE,
        flags,
        height,
        width,
        pitch,
        dds_depth,
        1,  # mipMapCount
        *reserved1,
    )
    caps_block = struct.pack("<5I", caps, caps2, 0, 0, 0)
    dx10_header = struct.pack(
        "<5I",
        dxgi_format,
        resource_dim,
        misc_flag,
        array_size,
        0,  # miscFlags2 (unknown alpha mode)
    )
    header = DDS_MAGIC + dds_header + pixel_format + caps_block + dx10_header
    assert len(header) == DDS_TOTAL_HEADER_SIZE
    return header + payload


def convert_texture_file(src: Path, dst_paths: list[Path]) -> tuple[TextureHeader, str]:
    raw = src.read_bytes()
    hdr, payload = parse_texture_bytes(raw, str(src))
    dxgi_fmt, bpp, label = VK_TO_DXGI[hdr.vk_format]
    dds_bytes = build_dx10_dds_bytes(
        view_type=hdr.view_type,
        width=hdr.width,
        height=hdr.height,
        depth=hdr.depth,
        dxgi_format=dxgi_fmt,
        bytes_per_pixel=bpp,
        payload=payload,
    )
    for dst in dst_paths:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(dds_bytes)
    return hdr, label


def parse_dx10_dds_header(raw: bytes) -> dict[str, int]:
    if len(raw) < DDS_TOTAL_HEADER_SIZE or raw[:4] != DDS_MAGIC:
        raise ValueError("invalid DDS magic or truncated header")
    dw_size, dw_flags, dw_h, dw_w, dw_pitch, dw_depth, dw_mips = struct.unpack_from("<7I", raw, 4)
    pf_size, pf_flags, fourcc = struct.unpack_from("<II4s", raw, 76)
    caps, caps2 = struct.unpack_from("<II", raw, 108)
    dxgi, dim, misc, arr, misc2 = struct.unpack_from("<5I", raw, 128)
    if dw_size != 124 or pf_size != 32 or fourcc != b"DX10":
        raise ValueError("unexpected DX10 DDS header layout")
    return {
        "flags": dw_flags,
        "width": dw_w,
        "height": dw_h,
        "depth": dw_depth,
        "pitch": dw_pitch,
        "mips": dw_mips,
        "caps": caps,
        "caps2": caps2,
        "dxgi_format": dxgi,
        "dimension": dim,
        "misc_flag": misc,
        "array_size": arr,
        "misc_flags2": misc2,
        "payload_bytes": len(raw) - DDS_TOTAL_HEADER_SIZE,
    }


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cases = [
            ("tex2d", VK_IMAGE_VIEW_TYPE_2D, 8, 4, 1, 109, 16, 2, D3D10_RESOURCE_DIMENSION_TEXTURE2D, 1, 1),
            ("tex3d", VK_IMAGE_VIEW_TYPE_3D, 4, 4, 3, 100, 4, 41, D3D10_RESOURCE_DIMENSION_TEXTURE3D, 3, 1),
            ("tex2d_arr", VK_IMAGE_VIEW_TYPE_2D_ARRAY, 4, 4, 5, 37, 4, 28, D3D10_RESOURCE_DIMENSION_TEXTURE2D, 1, 5),
        ]
        for name, vt, w, h, d, vk_fmt, bpp, exp_dxgi, exp_dim, exp_depth, exp_arr in cases:
            payload = bytes((i * 13 + 7) & 0xFF for i in range(w * h * d * bpp))
            hdr = TEXTURE_HEADER_STRUCT.pack(vt, w, h, d, vk_fmt, 0, 1, 1, 2, len(payload))
            src = tmp / f"{name}.texture"
            dst = tmp / f"{name}.dds"
            src.write_bytes(hdr + payload)
            convert_texture_file(src, [dst])
            parsed = parse_dx10_dds_header(dst.read_bytes())
            assert parsed["width"] == w and parsed["height"] == h, parsed
            assert parsed["depth"] == exp_depth and parsed["array_size"] == exp_arr, parsed
            assert parsed["dxgi_format"] == exp_dxgi and parsed["dimension"] == exp_dim, parsed
            assert parsed["payload_bytes"] == len(payload), parsed
            assert dst.read_bytes()[DDS_TOTAL_HEADER_SIZE:] == payload
            if vt == VK_IMAGE_VIEW_TYPE_3D:
                assert (parsed["flags"] & DDSD_DEPTH) != 0
                assert (parsed["caps2"] & DDSCAPS2_VOLUME) != 0
    print("[convert_texture_to_dds:PASS] 2D, 3D, and 2D-Array DX10 DDS round-trips verified")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert StoneAge `.texture` files to uncompressed DX10 `.dds`.")
    parser.add_argument("--self-test", action="store_true", help="Run round-trip self-tests and exit.")
    parser.add_argument("--src", type=Path, help="Single `.texture` file or directory containing `.texture` files.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        action="append",
        default=[],
        help="Destination directory (repeatable, e.g., assets_src/textures/... and assets/textures/...).",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.src is None or not args.out_dir:
        parser.error("--src and at least one --out-dir are required unless --self-test is set")

    sources = sorted(args.src.rglob("*.texture")) if args.src.is_dir() else [args.src]
    if not sources:
        parser.error(f"no .texture files found under {args.src}")

    for src in sources:
        rel = src.relative_to(args.src) if args.src.is_dir() else Path(src.name)
        dsts = [out_dir / rel.with_suffix(".dds") for out_dir in args.out_dir]
        hdr, label = convert_texture_file(src, dsts)
        print(
            f"[converted] {src.name} -> {hdr.width}x{hdr.height}x{hdr.depth} "
            f"view={hdr.view_type} {label} ({hdr.data_bytes}B payload, {len(dsts)} outputs)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
