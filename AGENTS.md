# ubuntunux_asset_manager 에이전트 작업 규칙 (`AGENTS.md`)

이 저장소는 Rust(`ubuntunux-engine`), Haskell(`ubuntunux-engine-hs`), Zig 등 여러 게임 엔진과 게임 프로젝트(`GoldenHammer`, `dino-lancer-v` 등)가 공용 서브모듈로 공유하는 **언어·런타임 중립 에셋 계약 및 제작/쿠킹 도구 모음**입니다.

---

## 0. 공용 서브모듈 동기화 & 비파괴 변경 게이트 (Shared Submodule Sync Gate)

`GoldenHammer`와 `dino-lancer-v`가 동일한 `ubuntunux_asset_manager`를 공유하므로, 셰이더/스키마/도구 충돌을 원천 차단하기 위해 아래 3단계를 반드시 준수합니다.

1. **착수 전 동기화 확인 (Pre-Work Sync Gate):**
   - 이 저장소를 수정하거나 신규 셰이더·스키마를 추가하기 전에 호스트 게임 루트에서 `python3 scripts/audit_submodule_sync.py --fetch --strict` (또는 `git fetch origin`으로 `HEAD..origin/main` 확인 + 형제 프로젝트 체크아웃 `HEAD`/`status --short` 확인)를 실행합니다.
   - `origin/main`보다 뒤처져 있거나 형제 프로젝트에 미푸시/미커밋 변경이 있으면 **즉시 작업을 멈추고 먼저 동기화(`git pull --ff-only` 또는 형제 커밋·푸시)한 뒤 착수**합니다.
2. **공용 셰이더 · 계약 Additive-Only:**
   - 기존 공용 셰이더의 디스크립터 바인딩·Push Constant·출력 포맷을 다른 엔진과 깨지게 덮어쓰지 않습니다.
   - 기존 계약을 그대로 재사용하되, 엔진 구조 차이로 레이아웃이 불가피하게 다를 때만 기존 파일을 보존하고 **구분된 신규 파일명으로 Additive-Only 추가**합니다(예: `*_compact_*.comp`, `*_atlas_*.comp`).
3. **상향(Bottom-Up) 반영 순서 & 교차 검증:**
   - 수정 후 본 저장소 자체 게이트(`cargo test --workspace` 및 관련 셰이더 쿠킹)를 통과시킵니다.
   - 커밋·푸시 및 포인터 갱신 순서는 항상 **`ubuntunux_asset_manager` → 엔진(`ubuntunux-engine` / `ubuntunux-engine-hs`) → 게임(`GoldenHammer` / `dino-lancer-v`)** 순으로 진행합니다.

---

## 1. 핵심 불변식

1. **런타임/렌더러 의존성 0%:** 본 워크스페이스(`core_ids`, `core_math`, `core_schema`, `engine_pipeline`, `forge_cli`)에는 `ash`, `winit`, `rapier3d`, `hecs`, `slotmap`, `gpu-allocator`, `swash`, `rustls` 등 런타임/렌더러/물리/윈도우 크레이트를 절대 추가하지 않습니다.
2. **안전성 및 결정론:** `[workspace.lints.rust] unsafe_code = "forbid"` 및 `clippy.toml` 금지 메서드(`Instant::now`, `SystemTime::now`)를 준수합니다.
3. **단일 파일 크기 제한:** 모든 `.rs` 파일은 **`≤ 600 LOC`**를 유지합니다.
4. **Additive-Only 스키마 진화 (`spec/schemas/`):** 동일 `schema_version` 내 기존 필드 삭제·이름 변경·바이너리 오프셋 변경을 금지하고, 기본값이 있는 선택 필드 추가만 허용합니다 (`#[serde(deny_unknown_fields)]` 금지).
5. **에셋 레이어 규칙 (`ADR-012`):** `blender_addon_v2.asset_layer.LayerExportContext`는 `.blend` 상위 `asset_layer.json`을 기준으로 소유 레이어 마운트 내부로만 익스포트하며, 다른 레이어로 복사하거나 비허용 덮어쓰기를 수행하지 않습니다.
6. **폐루프 오디오 규칙 (`ADR-013`):** `supercollider-mcp`는 Stage 0(오디션/프로토타이핑) 전용이며, 최종 진실 원천은 `SC_OUT_WAV`/`SC_PARAMS_JSON` 계약의 `.scd` NRT 레시피입니다. 모든 `.bank`는 `tools/audio/sc_pipeline.py bank` 및 `tools/audio/audit_audio.py --project-root .`를 통과해야 하며, `--allow-tonal`은 `vocal`/`ui`에만 허용하고 3D 원샷 SFX는 드라이(dry) 출력을 유지합니다.

---

## 2. 작업 완료 4단계 게이트

1. **정적 검증:** 경고/실패 0건 확인
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
2. **실행 검증:** `./run_test.sh --profile full --static --build` (결과는 Git 무시 대상 `tmp/<YYYYMMDD_HHMMSS>_<tag>/`에 보관·자동 정리)
   - `blender_addon_unittest`, `audio_dsp_unittest`, `visual_critic_unittest`, `sc_pipeline_self_test`, `forge_verify_golden`, `verify_cross_lang`, `forge_mcp_verify_dual`, `forge_cook_shd_suite` 모두 통과.
3. **변경 점검 및 문서 동기화 (`git commit` / `git push` 직접 실행 금지):**
   - `spec/ASSET_FORMAT_SPEC.md`, `README.md`, `AGENTS.md`를 코드 변경과 함께 동기화하고 `git status`를 점검합니다.
   - 에이전트는 절대 직접 `git commit`/`git push`를 실행하지 않습니다.
4. **브리핑:** 클릭 가능한 파일 링크, 불변식·검증 결과, 간결한 Conventional Commit 초안을 보고합니다.
