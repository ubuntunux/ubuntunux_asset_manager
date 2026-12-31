#!/usr/bin/env python3
"""Shared TTF/TTC glyph atlas baker matching StoneAge DynamicFontAtlas metrics.

Outputs:
  - Uncompressed R8_UNORM DX10 `.dds` atlas (2048x2048 default)
  - Optional `.png` visual preview
  - `.fontmeta.json` with normalized UV rects, bearings, advances, and line metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

# Constants matching StoneAge RustEngine3D/src/scene/dynamic_font_atlas.rs
DYNAMIC_FONT_ATLAS_SIZE = 2048
DYNAMIC_FONT_GLYPH_PADDING = 1
THIN_FONT_SUPERSAMPLE_4X_MAX_PX = 64
THIN_FONT_DILATE_SUBPX_RADIUS = 1
THIN_FONT_ADVANCE_PADDING_RATIO = 0.025
THIN_FONT_ALPHA_GAMMA = 0.90
THIN_FONT_ALPHA_CONTRAST = 0.45

DDS_MAGIC = b"DDS "
DXGI_FORMAT_R8_UNORM = 61
D3D10_RESOURCE_DIMENSION_TEXTURE2D = 3


def build_alpha_lut(gamma: float = THIN_FONT_ALPHA_GAMMA, contrast: float = THIN_FONT_ALPHA_CONTRAST) -> list[int]:
    lut: list[int] = []
    for i in range(256):
        if i == 0:
            lut.append(0)
        elif i == 255:
            lut.append(255)
        else:
            x = i / 255.0
            g = x ** gamma if abs(gamma - 1.0) > 1e-4 else x
            if contrast > 0.0:
                sm = g * g * (3.0 - 2.0 * g)
                v = g * (1.0 - contrast) + sm * contrast
            else:
                v = g
            lut.append(max(0, min(255, int(round(v * 255.0)))))
    return lut


def write_r8_unorm_dds(path: Path, width: int, height: int, pixels: bytes) -> None:
    assert len(pixels) == width * height
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000  # CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT
    dds_hdr = struct.pack("<7I11I", 124, flags, height, width, width, 1, 1, *([0] * 11))
    pf = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    caps = struct.pack("<5I", 0x1000, 0, 0, 0, 0)
    dx10 = struct.pack("<5I", DXGI_FORMAT_R8_UNORM, D3D10_RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(DDS_MAGIC + dds_hdr + pf + caps + dx10 + pixels)


def dilate_alpha(arr, radius: int):
    if radius <= 0 or np is None:
        return arr
    out = arr.copy()
    h, w = arr.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            y0, y1 = max(0, dy), h + min(0, dy)
            x0, x1 = max(0, dx), w + min(0, dx)
            sy0, sy1 = y0 - dy, y1 - dy
            sx0, sx1 = x0 - dx, x1 - dx
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], (arr[sy0:sy1, sx0:sx1] * 0.45).astype(np.uint8))
    return out


def collect_charset(preset: str, scan_dirs: list[Path], extra_text: str = "") -> list[str]:
    chars: set[int] = set()
    if preset in ("ascii", "common", "korean_common"):
        for cp in range(0x20, 0x7F):
            chars.add(cp)
    if preset in ("common", "korean_common"):
        # Punctuation, arrows, middle dot, symbols used in HUDs
        for ch in "·•…—–°±×÷★☆♥♦♣♠◆◇○●□■▲△▼▽◀▶→←↑↓₩“”‘’「」『』【】":
            chars.add(ord(ch))
    if preset == "korean_common":
        # Common Hangul syllables (curated high-frequency block + sample coverage)
        common_ko = (
            "가각간갇갈감갑값갓갔강갖같갚갛개객갤갬갭갯갱갸걀거걱건걷걸검겁것겄엉겅겉게겐겨격견결겸겹겼경곁계고곡곤곧골곰곱곳공곶과곽관괄광괘괴굉교구국군굳굴굶굵굽굿궁권궤귀규균귤그극근글긁금급긋긍기긴길김깁깃깊까깍깐깔깜깝깡깨꺼꺾껄껍껏껑께껴꼬꼭꼴꼼꼽꽂꽃꽉꽤꾸꾼꿀꿈꿉꿋끝끼낀낄"
            "나낙난날낡남납낫났낭낮낯낱내낸낼냄냅냉냐냥너넉넌널넓넘넣네넥넨넬넷녀녁년연념엽영곁녕노녹논놀놈놉농높놓놔뇌뇨누눈눌눕뉘뉴육느늑는늘늙능늦니닌닐님"
            "다닥단닫달닭닮담답닷당닿대댁댄댈댐댑댓댕더덕던덜덤덥덧덩덫덮데덱덴델뎀뎁도독돈돌돔돕돗동돼되된될됨두둑둔둘둠둡둥둬뒤뒷드득든듣들듬듭듯등디딘딜딤딥딧딩따딱딴딸땀땅때땐떠떡떤떨텀떻떼또똑뚫뚱뛰뜨뜯뜰뜻띠"
            "라락란랄람랍랏랑래랜랠램랩랭량러럭런럴럼럽럿렁레렉렌렐렘렙렛령로록론롤롬롭롯롱뢰료루룩룬룰룸룻룽뤼류륙륜률륨륭르륵른를름릅릇릉리릭린릴림립릿링"
            "마막만많말맑맘맙맛망맞맡매맥맨맬맵맷맹머먹먼멀멈멋멍메멘멜멤멧며면멸명몇모목몫몬몰몸몹못몽묘무묵묶문묻물뭄뭇뭉뭐뭔미민믿밀밈밉밋밍및밑"
            "바박반받발밝밟밤밥밧방밭배백밴밸뱀뱃뱅버벅번벌범법벗벙베벤벨벼벽변별볍병보복볶본볼봄봅봇봉봐뵈뷰브블비빅빈빌빔빗빙빛빠빡빨빵빼뻐뻔뻗뻘뼈뽑뿌뿐뿔쁘"
            "사삭산살삶삼삽삿상새색샌샐샘생샤서석섞선설섬섭섯성세센셀셈셋션소속손솔솜솟송솥쇄쇠쇼수숙순술숨숫숲쉬쉴쉼쉬스슨슬슴습승시식신실싫심십싯싱싶싸싹싼쌀쌍쌓써썩썰썹쎄쏘쏟쓰쓴쓸씀씌씨씩씬씹"
            "아악안앉않알앓암압앗았앙앞애액앤앨앰앱앵야약얀얄얇양어억언얹얼얽엄업없엇었엉에엑엔엘엠엡엣여역연열염엽엿영옆예옛오옥온올옮옳옷옹와완왕왜외왼요욕용우욱운울움웃웅워원월위윗유육윤율융으윽은을음응의이익인일읽잃임입잇있잉잊"
            "자작잔잖잘잠잡잣장잦재쟁저적전절젊점접젓정젖제젠젤젬젯조족존졸좀좁종좋좌죄주죽준줄줌줍중쥐즈즉즌즐즘증지직진질짐집짓징짙짚짜짝짠짧째쩌쩍쪼쭉찌찍"
            "차착찬찮찰참창찾채책챙처척천철첨첩첫청체쳐초촉촌총최추축춘출춤춥충취측층치칙친칠침칩칭"
            "카칸칼캄캐캠커컨컬컴컵컷케켄켈코콘콜콤콩콰쾌쿠쿨쿵쿼크큰클큼키킥킨킬킴"
            "타탁탄탈탐탑탓탕태택터턱턴털텀텁텅테텍텐텔템토톡톤톨톰톱통퇴투툰툴툼퉁튀트특튼틀틈티틱틴틸팀"
            "파팍판팔팜팝팟팡패팩팬퍼퍽펀펄펌펑페펜펠편평폐포폭폰폴표푸푹풀품풍퓨프플피픽핀필핍핑"
            "하학한할함합핫항해핵핸햄햇행향허헌헐험헛헤헬현혈협형혜호혹혼홀홈홉홍화확환활황회획횟효후훈훌훔훗휘휴흉흐흑흔흘흙흡흥희히힘"
        )
        for ch in common_ko:
            chars.add(ord(ch))
    for scan in scan_dirs:
        if scan.is_file():
            targets = [scan]
        elif scan.is_dir():
            targets = [p for p in scan.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".txt", ".md", ".data", ".hs", ".rs"}]
        else:
            continue
        for t in targets:
            try:
                text = t.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for ch in text:
                cp = ord(ch)
                if 0x20 <= cp <= 0xD7A3 or cp >= 0x2000:
                    chars.add(cp)
    for ch in extra_text:
        if ord(ch) >= 0x20:
            chars.add(ord(ch))
    return [chr(cp) for cp in sorted(chars)]


def bake_font_atlas(
    font_path: Path,
    pixel_size: int,
    atlas_size: int,
    chars: list[str],
    out_dds: Path,
    out_meta: Path,
    out_png: Path | None = None,
) -> dict:
    if Image is None or ImageFont is None or np is None:
        raise RuntimeError("Pillow and numpy are required for extract_font.py")

    supersample = 4 if pixel_size <= THIN_FONT_SUPERSAMPLE_4X_MAX_PX else 1
    render_px = pixel_size * supersample
    font = ImageFont.truetype(str(font_path), render_px)
    ascent_s, descent_s = font.getmetrics()
    ascent = ascent_s / supersample
    descent = descent_s / supersample
    line_height = ascent + descent
    lut = np.array(build_alpha_lut(), dtype=np.uint8)

    atlas = np.zeros((atlas_size, atlas_size), dtype=np.uint8)
    pad = DYNAMIC_FONT_GLYPH_PADDING
    cx, cy, shelf_h = pad, pad, 0
    glyphs: dict[str, dict] = {}
    packed = 0
    dropped = 0

    for ch in chars:
        bbox = font.getbbox(ch)
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        gw_s = max(0, x1 - x0)
        gh_s = max(0, y1 - y0)
        adv = float(font.getlength(ch)) / supersample
        if adv > 0.0:
            adv += pixel_size * THIN_FONT_ADVANCE_PADDING_RATIO

        if gw_s == 0 or gh_s == 0:
            glyphs[ch] = {
                "uv_min": [0.0, 0.0],
                "uv_max": [0.0, 0.0],
                "placement_left": 0.0,
                "placement_top": 0.0,
                "pixel_width": 0.0,
                "pixel_height": 0.0,
                "advance_x": round(adv, 4),
            }
            continue

        margin = supersample * 2
        canvas = Image.new("L", (gw_s + margin * 2, gh_s + margin * 2), 0)
        draw = ImageDraw.Draw(canvas)
        draw.text((margin - x0, margin - y0), ch, font=font, fill=255)
        if supersample > 1:
            tw = max(1, (canvas.width + supersample - 1) // supersample)
            th = max(1, (canvas.height + supersample - 1) // supersample)
            canvas = canvas.resize((tw, th), Image.Resampling.LANCZOS)
        arr = np.asarray(canvas, dtype=np.uint8)
        if supersample > 1:
            arr = dilate_alpha(arr, THIN_FONT_DILATE_SUBPX_RADIUS)
        arr = lut[arr]

        # Tight crop non-zero bounds after dilation
        ys, xs = np.nonzero(arr)
        if len(xs) == 0:
            continue
        c_y0, c_y1 = int(ys.min()), int(ys.max()) + 1
        c_x0, c_x1 = int(xs.min()), int(xs.max()) + 1
        crop = arr[c_y0:c_y1, c_x0:c_x1]
        gh, gw = crop.shape

        if cx + gw + pad > atlas_size:
            cx = pad
            cy += shelf_h + pad
            shelf_h = 0
        if cy + gh + pad > atlas_size:
            dropped += 1
            continue

        atlas[cy : cy + gh, cx : cx + gw] = crop
        glyphs[ch] = {
            "uv_min": [round(cx / atlas_size, 6), round(cy / atlas_size, 6)],
            "uv_max": [round((cx + gw) / atlas_size, 6), round((cy + gh) / atlas_size, 6)],
            "placement_left": round((x0 - margin) / supersample + c_x0, 3),
            "placement_top": round(ascent - ((y0 - margin) / supersample + c_y0), 3),
            "pixel_width": float(gw),
            "pixel_height": float(gh),
            "advance_x": round(adv, 4),
        }
        cx += gw + pad
        shelf_h = max(shelf_h, gh)
        packed += 1

    write_r8_unorm_dds(out_dds, atlas_size, atlas_size, atlas.tobytes())
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(atlas, mode="L").save(out_png)

    meta = {
        "schema_version": 1,
        "font_name": font_path.stem,
        "pixel_size": pixel_size,
        "atlas_width": atlas_size,
        "atlas_height": atlas_size,
        "atlas_format": "R8_UNORM",
        "supersample": supersample,
        "alpha_gamma": THIN_FONT_ALPHA_GAMMA,
        "alpha_contrast": THIN_FONT_ALPHA_CONTRAST,
        "ascent": round(ascent, 4),
        "descent": round(descent, 4),
        "line_height": round(line_height, 4),
        "packed_glyphs": packed,
        "dropped_glyphs": dropped,
        "glyphs": glyphs,
    }
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def run_self_test() -> int:
    # Find a usable TTF from sibling engine assets or system fonts.
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "assets" / "fonts" / "Pretendard-Regular.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font_path = next((c for c in candidates if c.is_file()), None)
    assert font_path is not None, f"no test TTF found in {candidates}"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dds = tmp / "test.dds"
        meta_p = tmp / "test.fontmeta.json"
        png = tmp / "test.png"
        sample_text = "GoldenHammer 황금해머 DinoLancerV 일식 달위상 0123456789"
        chars = collect_charset("ascii", [], sample_text)
        meta = bake_font_atlas(font_path, 24, 512, chars, dds, meta_p, png)
        assert meta["packed_glyphs"] >= 80, meta
        assert dds.stat().st_size == 148 + 512 * 512
        assert meta_p.is_file() and png.is_file()
        loaded = json.loads(meta_p.read_text(encoding="utf-8"))
        assert "A" in loaded["glyphs"]
        if "Pretendard" in font_path.name:
            assert "황" in loaded["glyphs"] and loaded["glyphs"]["황"]["pixel_width"] > 0
    print(f"[extract_font:PASS] font={font_path.name} packed={meta['packed_glyphs']} atlas=512px R8_UNORM")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bake TTF/TTC font into R8_UNORM DX10 DDS + .fontmeta.json.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--pixel-size", type=int, default=24)
    parser.add_argument("--atlas-size", type=int, default=DYNAMIC_FONT_ATLAS_SIZE)
    parser.add_argument("--preset", choices=["ascii", "common", "korean_common"], default="korean_common")
    parser.add_argument("--scan-text", type=Path, action="append", default=[])
    parser.add_argument("--out-dds", type=Path)
    parser.add_argument("--out-meta", type=Path)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.font or not args.out_dds or not args.out_meta:
        parser.error("--font, --out-dds, and --out-meta are required unless --self-test is set")

    chars = collect_charset(args.preset, args.scan_text)
    meta = bake_font_atlas(args.font, args.pixel_size, args.atlas_size, chars, args.out_dds, args.out_meta, args.out_png)
    print(
        f"[extract_font] {args.font.name} -> packed={meta['packed_glyphs']} "
        f"dropped={meta['dropped_glyphs']} atlas={args.atlas_size}px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
