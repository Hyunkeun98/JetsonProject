# Process Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 공정 0/4/9의 해당 축을 정상 데이터로 학습한 통계 모델로, 공정이 끝날 때마다 정상/이상을 판정해 MQTT로 발행한다.

**Architecture:** 순수 Python 핵심 모듈(`procmodel.py`: 구간 자르기·정렬·특징·점수·학습·저장)을 오프라인(학습/검증/재생 CLI)과 실시간(`process_detector.py`: record 기반 상태기계 + 작업 스레드)이 함께 쓴다. 설정은 설비 YAML의 `process_detector` 절, 정상 기준은 `<model_dir>/<id>.procmodel.json`.

**Tech Stack:** Python ≥3.8 표준 라이브러리(statistics, bisect, json, threading), paho-mqtt(기존), openpyxl(라벨 표, 선택 의존성 `tools`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-process-detector-design.md`

## Global Constraints

- torch·numpy 없이 동작(검출기 경로 전체). Python 3.8 문법.
- 샘플 주기 10 ms 가정, pad 0.5 s(50샘플), 정렬 ±0.3 s(30샘플), 빈틈 판정 30 ms 초과.
- 특징 하한 `[0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 0.05, 0.05, 0.05]`, Trq 시점별 표준편차 하한 0.15, 이동 판정 |Vel| > 5.
- 학습 제외: 공정 끝 없음, 또는 요약 특징 robust z(MAD) > 20.
- 여유값은 설정에서 읽음(파일에 저장하지 않음). ratio = 점수 / (임계 × 여유), 1 초과면 알람.
- 기존 GRU/deviation/리샘플러 동작과 설정은 바꾸지 않는다. `process_detector`가 없으면 기존과 동일.
- 테스트 데이터(JSONData, models, 실험 결과)는 커밋하지 않는다. 커밋은 사용자가 요청할 때만.

## Review Focus

- 같은 timestamp의 AxisData가 중복 수신 → 한 번만 쓴다 (test_duplicate_records_ignored).
- 공정 끝 뒤 AxisData가 끝내 안 옴 → ProcStart 시각이 끝+wait_timeout 지나면 `insufficient` 발행 (test_timeout_publishes_insufficient).
- 구간 안 30 ms 넘는 빈틈 → `insufficient`, 정상 판정 금지 (test_gap_publishes_insufficient).
- 첫 수신이 공정 도중(시작을 못 봄) → 그 공정은 판정하지 않음 (test_mid_process_start_skipped).
- 실시간 경로와 오프라인 점수가 같은 데이터에서 일치 (test_replay_matches_offline).

---

### Task 1: 설정 `process_detector` 절

**Files:** Modify `src/jetson_app/config.py`; Test `tests/test_process_detector_config.py`

**Interfaces:** Produces `ProcessSpec(name, state_tag, pos_tag, vel_tag, trq_tag, label_column, margin_summary, margin_spike)`, `ProcessDetectorConfig(publish_topic, processes: tuple[ProcessSpec,...], pad_s=0.5, align_s=0.3, wait_timeout_s=5.0)`, `EquipmentConfig.process_detector: ProcessDetectorConfig | None`.

- [ ] 테스트: 정상 파싱(nx5 3공정), 없으면 None, 이름 중복/여유 ≤0/태그가 all_tags에 없으면 ConfigError.
- [ ] 구현 후 기존 config 테스트 포함 통과. `configs/nx5_servo.yaml`에 절 추가(spec 값).

### Task 2: 핵심 모델 `procmodel.py`

**Files:** Create `src/jetson_app/procmodel.py`; Test `tests/test_procmodel.py`

**Interfaces:**
- `AxisSeries(times_ns: list[int], pos, vel, trq: list[float])` (정렬·중복 제거된 10 ms 열)
- `cut_raw(series, start_ns, n_pre, n_total) -> tuple[list,list,list] | None` (start 이상 첫 샘플 기준, 빈틈 >30 ms면 None)
- `ProcessModel` dataclass: name, length(L), pad(M), align(A), ref_pos, trq_mean, trq_std, feat_mean, feat_std, thr_summary, thr_spike, train_runs, n_cycles, excluded, created
- `features(pos, vel, trq, duration_s) -> list[float]`
- `align(ref_pos, raw, A) -> window(L)`; raw 길이 L+2A
- `score(model, raw, duration_s) -> Score(summary, spike, top_feature, top_time_s)`
- `train_process(name, cycles: list[Cycle], pad, align) -> ProcessModel` (Cycle = run, n, raw(L_max+2A), duration_s); 중앙값 길이·ref·제외·LOO 임계 포함
- `save_models(path, models: dict)`, `load_models(path) -> dict[str, ProcessModel]`

- [ ] 테스트: 합성 사다리꼴 이동 파형 20사이클 학습 → 같은 분포 사이클 ratio<1, Trq +3 수준 이동 사이클 summary ratio>1, 20 ms 튐 사이클 spike>1, 0.1 s 밀린 사이클도 정렬 후 정상, robust z>20 사이클은 excluded, 저장→로드 왕복 동일.

### Task 3: 기록 데이터 읽기·라벨 `procdata.py`

**Files:** Create `src/jetson_app/procdata.py`; Test `tests/test_procdata.py`

**Interfaces:** `read_run(run_dir) -> list[Record]`(DX_*.json 전부, timestamp 정렬·중복 제거); `series_for(records, spec) -> AxisSeries`; `intervals_for(records, state_tag) -> list[(start_ns, end_ns|None)]`; `cycles_for(records, spec, pad, align, length_hint=None)`; `read_labels(path) -> dict[run, dict[column, str]]` (.xlsx/.csv).

- [ ] 테스트: 임시 폴더에 작은 JSON 두 토픽 → 구간·시리즈·중복 제거, 나노초 timestamp, csv 라벨.

### Task 4: 실시간 검출기 `process_detector.py`

**Files:** Create `src/jetson_app/process_detector.py`; Test `tests/test_process_detector.py`

**Interfaces:** `ProcessDetector(config: ProcessDetectorConfig, models: dict[str, ProcessModel])`, `.add(record: Record) -> list[dict]` (발행 레코드 dict, spec 형식); `ProcessDetectorWorker(detector, publish: Callable[[dict], None])` 큐·스레드, `.submit(record)`, `.stop()`.

- [ ] 테스트: Review Focus 4개 + 정상 공정 1건 ok 발행·alarm 판정, 판정 후 오래된 샘플 정리.

### Task 5: CLI `jetson-procmodel train|validate|replay`

**Files:** Create `src/jetson_app/procmodel_cli.py`; Modify `pyproject.toml`; Test `tests/test_procmodel_cli.py`

- [ ] train: 라벨 `정상` (run, 열)만 학습, 결과 요약 출력·저장. validate: 공정별 leave-one-run-out 오탐 + `이상` run 검출 표. replay: run 폴더를 메시지 단위 시간순으로 detector에 흘려 발행 레코드 표.
- [ ] test_replay_matches_offline: 합성 run 폴더에서 replay ratio == 오프라인 score ratio.

### Task 6: 실시간 연결

**Files:** Modify `src/jetson_app/pipeline.py`, `src/jetson_app/subscriber_cli.py`; Test `tests/test_pipeline_process_detector.py`

- [ ] on_record에서 worker.submit, 발행은 `process_detector.publish_topic`. 모델 파일 없으면 경고 1회 후 판정 없음. 기존 파이프라인 테스트 통과.

### Task 7: 실제 데이터 확인·문서

- [ ] train/validate를 JSONData로 실행 → 검출 37/37, 오탐 0 (scratchpad `stat_loro.py`와 같은 숫자인지 비교). replay로 run9_zerror_2·run7_xerror·run8_cverror 알람 확인.
- [ ] README에 사용법 절 추가.
