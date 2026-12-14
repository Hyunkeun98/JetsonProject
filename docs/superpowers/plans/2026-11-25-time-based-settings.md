# 길이 설정 초 단위화 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 설정의 길이 값을 초로 적을 수 있게 하고, 코드 안 고정 길이와 studio 마법사가 수집 간격(100ms/10ms)을 따르게 한다.

**Architecture:** `load_equipment_config`가 초 단위 키를 읽어 `resample_interval_ms`로 스텝 수로 바꿔 기존 `EquipmentConfig` 정수 필드에 넣는다. 나머지 코드는 그대로. 학습/기준값 이탈의 최소 표본 수는 "10초"를 간격으로 환산한다. studio 마법사는 수집 폴더의 record 간격을 재서 설정에 쓴다.

**Tech Stack:** Python 3.8, PyYAML, pytest (`uv run pytest`, 작업 폴더 `jetson_app/`)

**Spec:** `docs/superpowers/specs/2026-11-25-time-based-settings-design.md`

## Global Constraints

- 변환식: `steps = max(1, round(seconds * 1000 / resample_interval_ms))`.
- 새 키와 기존 키 쌍: `window_seconds`↔`window_size`, `alarm.confirm_seconds`↔`alarm.confirm_steps`, `deviation.confirm_seconds`↔`deviation.confirm_steps`, `calibration.min_seconds`↔`calibration.min_samples`, `training.max_seconds`↔`training.max_samples`. 둘 다 있으면 `ConfigError`.
- 아무것도 안 적었을 때 기본값은 지금 스텝 수 그대로(경보 3, 기준값 이탈 1, 학습 상한 20,000).
- 100ms 기존 설정·artifact는 결과가 바뀌면 안 된다. artifact 형식·호환성 검사는 그대로.
- 마법사가 간격을 못 재면 100ms.

## Review Focus

- `window_seconds`와 `window_size`가 둘 다 없을 때 → 지금처럼 "missing required field: window_size" 류 오류(메시지에 두 이름 모두).
- 초 값이 0, 음수, 문자열, bool → `ConfigError`(기존 `_positive_number` 규칙).
- 초 값이 간격보다 짧음(예: 0.001초, 100ms) → 1스텝(0이 되면 안 됨).
- `resample_interval_ms` 검증보다 먼저 초 변환이 일어나 0으로 나눔 → 간격 검증 뒤에 변환.
- 수집 폴더에 record가 1개뿐이거나 timestamp가 깨짐 → 마법사가 100ms로 진행.

---

### Task 1: 설정 로더의 초 단위 키

**Files:**
- Modify: `src/jetson_app/config.py` (`load_equipment_config`, `_parse_alarm`, `_parse_training`, `_parse_deviation`, `_DEVIATION_OPTIONS`)
- Test: `tests/test_config_seconds.py` (새 파일)

**Interfaces:**
- Produces: `seconds_to_steps(seconds: float, interval_ms: int) -> int` in `config.py`. `_parse_alarm(raw, interval_ms)`, `_parse_training(raw, interval_ms)`, `_parse_deviation(raw, taken_names, interval_ms)`로 인자 추가. `EquipmentConfig` 필드는 그대로.

- [ ] **Step 1: 실패하는 테스트** (`tests/test_config_seconds.py`, YAML은 기존 test_config의 최소 설정 + 아래 키)
  - `test_seconds_keys_at_100ms_match_old_step_values`: interval 100, `window_seconds: 3`, `alarm: {confirm_seconds: 0.3}`, `calibration: {max_duration: 7d, min_seconds: 300}`, `training: {max_seconds: 2000}` → `window_size == 30`, `alarm.confirm_steps == 3`, `calibration.min_samples == 3000`, `training.max_samples == 20000`.
  - `test_same_seconds_at_10ms_give_ten_times_the_steps`: 위와 같은 초, interval 10 → 300, 30, 30000, 200000.
  - `test_deviation_confirm_seconds`: interval 10, `deviation: {signals: {x: "a:b"}, confirm_seconds: 0.05}` → `deviation.confirm_steps == 5`.
  - `test_both_keys_is_an_error` (parametrize 5쌍) → `ConfigError`, 메시지에 두 키 이름.
  - `test_missing_window_names_both_keys`: 둘 다 없음 → `ConfigError` 메시지에 `window_size`와 `window_seconds`.
  - `test_bad_seconds_values` (0, -1, "3", True) → `ConfigError`.
  - `test_seconds_shorter_than_interval_is_one_step`: `window_seconds: 0.001`, interval 100 → `window_size == 1`.
  - `test_old_step_keys_unchanged`: 기존 `configs/nx5.yaml` 로드 결과의 window_size 30, confirm_steps 3, min_samples 3000.

- [ ] **Step 2: 실행해서 실패 확인** — `uv run pytest tests/test_config_seconds.py -q` → FAIL(키를 모름/필드 없음).

- [ ] **Step 3: 구현** — `seconds_to_steps` 추가. 필수 필드 검사에서 `window_size`를 빼고, `resample_interval_ms` 검증 뒤에 window 쌍을 처리(둘 다 없으면 두 이름을 담은 오류). 각 섹션 파서는 `interval_ms`를 받아 쌍 중 하나를 읽는다. `_DEVIATION_OPTIONS`에 `confirm_seconds` 추가. 초 값 검증은 `_positive_number`, 스텝 값은 기존 `_positive_int`.

- [ ] **Step 4: 통과 확인** — `uv run pytest tests/test_config_seconds.py tests/test_config.py tests/test_config_deviation.py -q` → 모두 PASS.

- [ ] **Step 5: 커밋** — `git add src/jetson_app/config.py tests/test_config_seconds.py` / `feat: seconds-based length keys in equipment config`

### Task 2: 코드 안 최소 표본 수를 10초로

**Files:**
- Modify: `src/jetson_app/training.py` (`MIN_REGIME_SAMPLES` 주변, `train_model`이 `compute_regime_error_stats` 부르는 곳)
- Modify: `src/jetson_app/deviation.py` (`_MIN_FIT_STEPS`, `fit_deviation`)
- Test: `tests/test_training.py`, `tests/test_deviation.py`에 추가

**Interfaces:**
- Consumes: `seconds_to_steps` (Task 1)
- Produces: `training.MIN_REGIME_SECONDS = 10.0`, `training.min_regime_samples(interval_ms: int) -> int`(interval_ms ≤ 0이면 100, 아니면 `seconds_to_steps(10, interval_ms)`), `deviation.MIN_FIT_SECONDS = 10.0`.

- [ ] **Step 1: 실패하는 테스트**
  - `test_min_regime_samples_follows_interval`: `min_regime_samples(100) == 100`, `(10) == 1000`, `(0) == 100`.
  - `test_fit_deviation_needs_ten_seconds_at_10ms`: interval 10, baseline/settle 기본, 샘플 999개 → `ValueError`에 "1000", 1000개는 통과(값은 상수+작은 잡음).
- [ ] **Step 2: 실패 확인** — `uv run pytest tests/test_training.py tests/test_deviation.py -q -k "min_regime or ten_seconds"` → FAIL.
- [ ] **Step 3: 구현** — `train_model`은 `min_samples=min_regime_samples(resample_interval_ms)`로 넘긴다. `fit_deviation`의 `needed`는 `max(seconds_to_steps(MIN_FIT_SECONDS, interval_ms), 4 * (...))`.
- [ ] **Step 4: 통과 확인** — `uv run pytest tests/test_training.py tests/test_deviation.py -q` → PASS.
- [ ] **Step 5: 커밋** — `feat: minimum regime/fit sizes scale with grid interval`

### Task 3: studio 마법사가 수집 간격을 따른다

**Files:**
- Modify: `src/jetson_app/studio/wizard.py` (`analyze`, `_config_dict`, `save_config`, 새 `measure_interval_ms`)
- Modify: `src/jetson_app/studio/controller.py` (`train`에서 간격 측정 후 `save_config`에 전달)
- Test: `tests/test_studio_wizard.py`에 추가

**Interfaces:**
- Consumes: `datalist_to_config.suggest_interval_ms(intervals_ms) -> int | None`, `timeparse.parse_dx1_timestamp`
- Produces: `wizard.measure_interval_ms(data_dir, max_records_per_file: int = 2000) -> int`(파일별로 앞부분 record의 연속 timestamp 차이를 모아 `suggest_interval_ms`, 없으면 100). `wizard.save_config(workspace, tags, interval_ms: int = 100) -> EquipmentConfig`.

- [ ] **Step 1: 실패하는 테스트**
  - `test_measure_interval_ms_reads_10ms_data`: tmp 폴더에 `DX_A.json` 한 줄 `{"records":[...]}` 레코드 50개, timestamp 10ms 간격(DX1 형식 `2026-11-25T02:01:04.753731640+0000`) → 10.
  - `test_measure_interval_ms_falls_back_to_100`: 레코드 1개 / 빈 폴더 / 깨진 timestamp → 100.
  - `test_save_config_uses_interval_and_seconds_keys`: `save_config(ws, ["m:pos"], interval_ms=10)` → `resample_interval_ms == 10`, `window_size == 300`; 저장된 YAML 텍스트에 `window_seconds` 있고 `window_size` 없음.
  - 기존 `test_save_config_writes_a_valid_deviation_config`는 그대로 통과(기본 100 → window 30).
- [ ] **Step 2: 실패 확인** — `uv run pytest tests/test_studio_wizard.py -q` → FAIL.
- [ ] **Step 3: 구현** — `_config_dict(settings, tags, interval_ms)`는 `resample_interval_ms: interval_ms`, `window_seconds: 3`, `calibration: {max_duration: 7d, min_seconds: 300}`. `analyze(data_dir)`는 `analyze_tags(path, interval_ms=measure_interval_ms(path))`. `controller.train`은 락 안에서 `directory`를 먼저 잡고 `wizard.save_config(self._workspace, tags, wizard.measure_interval_ms(directory))`.
- [ ] **Step 4: 통과 확인** — `uv run pytest tests/test_studio_wizard.py tests/test_studio_controller.py tests/test_studio_flow.py tests/test_studio_trainer.py -q` → PASS.
- [ ] **Step 5: 전체 확인** — `uv run pytest -q` → 전부 PASS(이전과 같은 개수 + 새 테스트).
- [ ] **Step 6: 커밋** — `feat: studio wizard uses the collected data interval`
