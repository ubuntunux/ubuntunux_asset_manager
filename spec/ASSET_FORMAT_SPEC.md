# Ubuntunux Asset Format Specification (`spec v1`)

언어와 엔진 런타임(Rust `ubuntunux-engine`, Haskell `HulkanEngine3D`, Zig 엔진 등)에 **무관하게 동일한 에셋 제작·익스포트 파이프라인과 동일한 읽기 로직**을 공유하기 위한 규범 명세입니다.

`StoneAge`의 형제 서브모듈(`RustEngine3D` + `rust_engine_3d_asset_manager`) 패턴과 동일하게, 아래 디렉터리 세트는 별도 저장소 **`ubuntunux_asset_manager`**로 그대로 분리해 여러 언어의 게임 프로젝트에서 공용 서브모듈로 마운트할 수 있습니다.

```text
ubuntunux_asset_manager/          # 전 언어 공용 서브모듈 (Rust/Haskell/Zig)
├── spec/                         # 본 명세, schemas/*.schema.json, golden_fixtures/, verify_cross_lang.py
├── blender_addon_v2/             # 순수 Python 5종 익스포터 + asset_layer.py + ingest_raw(.blend 저장) + 순수 Python 4방향 프리뷰
├── shaders/                      # 공용 Slang/GLSL 소스
├── studio_web/                   # WebSocket 실시간 튜닝 스튜디오 UI
├── tools/
│   ├── audio/                    # ADR-013 폐루프 프로시저럴 오디오 (dsp_core, sc_pipeline, audit_audio, _template_nrt.scd)
│   ├── cleanup_tmp_runs.py       # 로컬 tmp/ 자동 정리기
│   ├── spec_tool.py              # 전 언어 공용 Haskell 아웃라이너 슈퍼 헤더(spec_headers) CLI
│   ├── visual_critic/            # 3계층 비주얼 교차 검증(Tier 1A/1B/2 GPU/3 컨택트 시트) & 캡처 러너
│   ├── verify_asset_manager.py   # 독립 검증 러너 (`run_test.sh` 진입점)
│   └── visualize_data.py         # 웹 Data Atlas 생성기
└── crates/                       # 0% 런타임/렌더러 의존성 워크스페이스
    ├── core_ids/                 # Handle<T>, AssetGuid
    ├── core_math/                # LH Y-Up, YZX Euler, Reversed-Z 수학
    ├── core_schema/              # 순수 데이터/스키마 DTO
    ├── engine_pipeline/          # asset_db, cook_3d, cook_tex, cook_audio, cook_shd
    └── forge_cli/                # 독립 쿠커 CLI & MCP 서버 (8종 도구)
```

---

## 1. 좌표계 · 단위 · 행렬 규약

| 항목 | 규범 값 |
| :--- | :--- |
| **좌표계** | Left-Handed, `+Y Up`, `+Z Forward`, `+X Right` |
| **Blender 변환** | Blender `RH Z-Up (x, y, z)` → Engine `LH Y-Up (x, z, y)` |
| **단위** | 길이 `m`, 각도 `rad` (일부 카메라 `deg` 명시), 시간 `sec` / `ticks` |
| **깊이 버퍼** | Reversed-Z (`near = 1.0`, `far = 0.0`) |
| **행렬 레이아웃** | Column-major `4×4` (`[[f32; 4]; 4]`) |
| **삼각형 와인딩** | Outward Clockwise (CW) |

---

## 2. 멀티 엔진 Git Submodule 운영 · 스키마 진화 규칙

1. **Additive-Only Evolutions (`schema_version` 동일 메이저 내):**
   - 기존 JSON 필드 삭제·이름 변경·바이너리 오프셋 변경을 **금지**하고, 기본값이 있는 선택 필드 추가만 허용합니다.
   - 모든 언어의 파서는 **알 수 없는 JSON 키를 무시**해야 합니다:
     - Rust (`serde`): 기본 동작 (단 `#[serde(deny_unknown_fields)]` 금지)
     - Haskell (`aeson`): 기본 동작
     - Zig (`std.json`): `.ignore_unknown_fields = true`
2. **크로스-언어 JSON 구조 원칙:**
   - 신규 컬렉션은 동적 키 맵 대신 `{ "id": "...", ... }` **배열** 권장 (`frontier_catalog.json` 패턴).
   - Enum은 `{"kind": "snake_case", ...}` **내부 태그** 사용.
   - `.matinst` 등 재질 파일은 소스 언어 경로 대신 언어 중립 논리 ID **`"shader": "passes/static_pbr"`**를 포함합니다.
3. **서브모듈 버전 관리:**
   - 서브모듈 수정 시 항상 `git checkout main && git pull --rebase` 후 작업하고, **서브모듈 먼저 push → 부모 gitlink 커밋 push** 순서를 지킵니다.
   - `git config push.recurseSubmodules check`를 활성화해 미푸시 서브모듈 커밋 참조를 방지합니다.
   - 각 엔진 저장소는 안정 태그(`v1.x.y`)에 핀(Pin)하고, 업그레이드 시 `forge_cli verify-golden` 및 `python3 spec/verify_cross_lang.py`를 통과시킵니다.

---

## 3. 익스포트 산출물 포맷 명세

### 3.1 셰이더: `<name>.spv` + `<name>.reflect.json`
- **`.spv`:** Little-endian `u32` 배열, 매직 `0x07230203`.
- **`.reflect.json` (`ShaderReflectArtifact`, `schema_version = 1`):**
  - `logical_shader_id`, `frontend` (`"slang" | "glsl"`), `stage` (`"vertex" | "fragment" | "compute"`), `entry_point`, `spv_path`, `spv_blake3`, `word_count`.
  - `reflection`: `push_constant_bytes` (`≤ 128`), `push_constant_members[]`, `descriptors[]` (`set`, `binding`, `descriptor_type`, `name`, `count`, `byte_size`), `inputs[]`, `outputs[]`.
  - Haskell/Zig 엔진은 별도 SPIR-V 리플렉션을 구현하지 않고 `.reflect.json`만으로 파이프라인 레이아웃을 생성합니다.

### 3.2 텍스처: `<name>.dds` + `<name>.tail.dds` (DX10, `148 B` 헤더)
- Bytes `0..4`: `b"DDS "`
- Bytes `4..128`: 표준 `DDS_HEADER` (`height` at `12..16`, `width` at `16..20`, `mipMapCount` at `28..32`, little-endian `u32`)
- Bytes `128..148`: `DDS_HEADER_DXT10` (`dxgiFormat` at `128..132`, little-endian `u32`: `BC7_UNORM = 98`, `BC7_UNORM_SRGB = 99`, `BC5_UNORM = 83`, `BC4_UNORM = 80`, `R8G8B8A8_UNORM = 28`, `R8G8B8A8_UNORM_SRGB = 29`)
- Bytes `148..`: Mip0부터 순차 배치된 텍스처 페이로드. `.tail.dds`는 `≤ 64×64` Mip-Tail 선로딩용 동일 포맷 파일.

### 3.3 지형: `<name>.hfield` (UTF-8 JSON)
- `width`, `height` (`u32 ≥ 2`), `cell_size_m` (`f32`), `origin_xz` (`[f32; 2]`)
- `heights` (`f32[width * height]`, row-major `gz * width + gx`)
- `hole_mask` (`bool[width * height]`, `true`이면 구멍/동굴 입구 → `sample_height`는 `None`)

### 3.4 도메인 JSON: `.model`, `.fx`, `.scene`, `.scenario`, `.matinst`, `.bank.json`
- `GLTF_SEPARATE` (`.gltf` + `.bin`) 표준 메쉬를 논리 경로로 참조합니다.
- 모든 파일은 `schemas/*.schema.json` 및 `golden_fixtures/`와 호환됩니다.
- **하이브리드 오디오 뱅크 명세 (`HybridAudioBankSpec.schema.json`, `ADR-013` Additive-Only 필드):**
  - `category?: string | null` — 음향 감사 카테고리(`"ambient" | "creature" | "vocal" | "sfx" | "ui"`).
  - `layers[].params?: any` — SuperCollider NRT 레시피에 `SC_PARAMS_JSON` 환경 변수(임시 JSON 파일)로 전달되는 선택적 튜닝 파라미터 객체.

### 3.5 아카이브: `UBPK` v1 (`<name>.ubpk`, little-endian)
```text
[0..4]                       magic = b"UBPK"
[4..8]                       version: u32 = 1
[8..16]                      manifest_len: u64
[16 .. 16+manifest_len]      SignedAssetManifest UTF-8 JSON bytes
[+0..+4]                     record_count: u32
repeat record_count times:
  path_len: u32
  path: utf8[path_len]
  data_offset: u64           # payload_blob 시작점 기준 오프셋
  compressed_len: u64
  uncompressed_len: u64
  compression_tag: u8        # 0 = none, 1 = lz4, 2 = zstd
  blake3: u8[32]             # 압축 전 원본 데이터의 BLAKE3 다이제스트
payload_blob: bytes[...]
```

### 3.6 레이어 매니페스트: `asset_layer.json` (`ADR-012`)
- 각 엔진/게임 저장소 루트에 배치하여 파일 복사 없이 **자식(게임) → 부모(엔진)** 우선순위 오버레이 스택을 정의합니다 (`AssetLayerManifest.schema.json`).
- 필수 필드: `schema_version` (`1`), `layer_id` (`^[a-z0-9][a-z0-9_-]*$`), `kind` (`"engine"` | `"game"`), `mounts` (`[{ "prefix", "dir" }]`, 비어 있을 수 없음).
- 선택 필드: `source_dir` (상대 경로), `parents` (현재 루트 기준 상대 경로 배열, `..` 허용, 순환/중복 `layer_id`/깊이 `> 8`/`engine → game` 상속 금지), `allowed_overrides` (이 레이어가 마운트한 접두사로 시작하는 논리 경로 목록).
- Unknown 필드는 Additive-Only 규칙에 따라 무시됩니다.
- **해석 및 덮어쓰기 정책:**
  - 논리 경로(`assets/...`, `game_data/...`, `shaders/...`)는 그대로 유지하며, 스택을 DFS(자식 우선, `parents` 나열 순)로 평탄화해 탐색합니다.
  - 동일 논리 경로가 하위(부모) 레이어에도 존재할 때 `allowed_overrides`에 없으면 **예상치 못한 덮어쓰기**로 보고하며, `engine_cli asset-layers --strict` 및 `gh_cli validate-campaign`에서 실패합니다.
  - 배포(`.ubpk`) 시 `PakBuilder::build_from_vfs`가 레이어 VFS로 읽어 단일 아카이브로 병합합니다.
  - Blender 익스포트(`blender_addon_v2/asset_layer.py`)는 `.blend` 위치에서 위로 올라가며 소유 레이어를 식별하고, 출력 경로를 소유 레이어 마운트 내부로만 제한합니다.

---

## 4. 검증 명령

```bash
# 0% 런타임 의존성 CLI로 골든 픽스처 생성/검증 (Rust)
forge_cli dump-spec-schemas --out-dir spec/schemas
forge_cli generate-golden --spec-dir spec
forge_cli verify-golden --spec-dir spec

# 독립 비-Rust 리더로 동일 골든 픽스처 바이트 단위 검증 (Python stdlib 전용)
python3 spec/verify_cross_lang.py --spec-dir spec
```
