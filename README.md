# ubuntunux_asset_manager

Rust(`ubuntunux-engine`), Haskell(`ubuntunux-engine-hs`), Zig 등 여러 엔진과 게임 프로젝트(`GoldenHammer`, `dino-lancer-v` 등)가 공용 서브모듈로 공유하는 **언어·런타임 중립 에셋 포맷 계약 · 제작 · 쿠킹 도구 저장소**입니다.

## 워크스페이스 구조

```text
ubuntunux_asset_manager/
├── Cargo.toml                  # 0% 런타임 의존성 5-크레이트 워크스페이스
├── clippy.toml / rustfmt.toml  # 결정론 및 포맷 규약
├── run_test.sh                 # 로컬 tmp/<YYYYMMDD_HHMMSS>_<tag>/ 보관 + 자동 정리 검증 진입점
├── spec/                       # ASSET_FORMAT_SPEC.md, schemas/(27종), golden_fixtures/, verify_cross_lang.py
├── shaders/                    # 공용 Slang/GLSL 소스
├── blender_addon_v2/           # Blender 5.3.1 5종 익스포터 + asset_layer.py(ADR-012) + ingest_raw + 4방향 프리뷰
├── studio_web/                 # 실시간 튜닝 스튜디오 웹 UI
├── tools/
│   ├── audio/                  # ADR-013 폐루프 프로시저럴 오디오 (dsp_core, sc_pipeline, audit_audio, templates/_template_nrt.scd, tests/)
│   ├── cleanup_tmp_runs.py     # 로컬 tmp/ 3단 자동 정리기
│   ├── spec_tool.py            # 전 언어 공용 Haskell 아웃라이너 슈퍼 헤더(spec_headers) CLI
│   ├── visual_critic/          # 3계층 비주얼 교차 검증(Tier 1A/1B/2 GPU DINOv2+CLIP/3 컨택트 시트) & 캡처 러너
│   ├── verify_asset_manager.py # 통합 검증 러너
│   └── visualize_data.py       # 웹 Data Atlas 생성기
└── crates/
    ├── core_ids/               # Handle<T>, AssetGuid (Layer 0)
    ├── core_math/              # LH Y-Up, YZX Euler, Reversed-Z 수학 (Layer 0)
    ├── core_schema/            # 순수 데이터/스키마 DTO (Layer 0)
    ├── engine_pipeline/        # asset_db, cook_3d, cook_tex, cook_audio, cook_shd
    └── forge_cli/              # 독립 쿠커 CLI & MCP 서버 (8종 도구)
```

## 빠른 시작

```bash
# 전체 검증 (정적 검사 + 릴리스 빌드 + Blender/Audio/Golden/Cross-Lang/MCP/Shader 스위트)
./run_test.sh --profile full --static --build
./run_test.sh --profile quick
./run_test.sh --self-test

# 포맷 · 린트 · 테스트
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# 크로스-언어 골든 픽스처 검증 (Rust / Python stdlib)
cargo run --release -p forge_cli -- verify-golden --spec-dir spec
python3 spec/verify_cross_lang.py --spec-dir spec

# 폐루프 프로시저럴 오디오 파이프라인 (ADR-013, forge_cli 자동 탐색)
python3 tools/audio/sc_pipeline.py --self-test
python3 tools/audio/sc_pipeline.py bank --spec <path/to/id.bank.json> --out-logical assets/audio
python3 tools/audio/audit_audio.py --project-root <game_or_engine_root>
```

## 엔진 · 게임 프로젝트 연동 가이드

1. **서브모듈 추가 (안정 태그/커밋 기준):**
   ```bash
   git submodule add https://github.com/ubuntunux/ubuntunux_asset_manager ubuntunux_asset_manager
   ```
2. **레이어 매니페스트 배치 (`ADR-012`):**
   - 각 엔진(`kind: "engine"`)과 게임(`kind: "game"`, `parents: ["<engine_rel_path>"]`) 루트에 `asset_layer.json`을 둡니다.
3. **엔진별 소비 방식:**
   - **Rust (`ubuntunux-engine` / `GoldenHammer`):** `Cargo.toml`에서 `core_ids`, `core_math`, `core_schema`, `engine_pipeline`을 서브모듈 경로로 직접 참조합니다.
   - **Haskell (`ubuntunux-engine-hs` / `dino-lancer-v` 등):** `forge_cli`(셰이더 `.spv`+`.reflect.json`, DDS, `.hfield`, `.ogg`/`.bank`, MCP) · `blender_addon_v2` · `tools/audio/`를 CLI/파일 포맷 계약([ASSET_FORMAT_SPEC.md](spec/ASSET_FORMAT_SPEC.md))으로만 소비합니다.
4. **런타임 불변식:**
   - 모든 파서는 알 수 없는 JSON 키를 무시합니다(Additive-Only).
   - 셰이더는 `forge_cli cook-shd`가 출력한 `.spv`와 `.reflect.json`만 읽어 파이프라인 레이아웃을 구성합니다.

## 라이선스

BSD 2-Clause License — [LICENSE](LICENSE)
