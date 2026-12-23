# 공정 단위 통계 정상 모델 (process detector) 설계

작성 2026-12-23. 사용자와의 대화에서 정한 내용을 기록한다.

## 의도

NX5 라인의 공정 알람은 공정 0(X축), 공정 4(Z축), 공정 9(CV축)에서만 난다. 이 세 공정에 대해
**정상 데이터만으로 학습한 통계 기반 정상 모델**을 만들고, **각 공정이 끝난 직후**(사이클 끝까지
기다리지 않음) 정상/이상을 판정해 MQTT로 발행한다.

사용자 요구: 에러 검출 100%, 정상 오탐 0건. 데이터가 적어도 이것이 지켜져야 한다.
GRU, 오토인코더(1·2차), Isolation Forest는 같은 데이터에서 이 요구를 맞추지 못했다
(오프라인 실험, 2026-12-17~23). 통계 방식은 공정별 여유값을 주면 현재 데이터에서
검출 37/37, 정상 run을 하나씩 뺀 검증에서 오탐 0/158을 맞춘다.

## 목표

- 공정 0/4/9의 해당 축 Pos/Vel/Trq(10 ms 원본)만 본다.
- 학습: 기록된 JSON 폴더 + 공정별 정상/이상 표(`JSONData정보.xlsx` 형식)로 정상 기준 파일을 만든다.
  나중에 다른 사람이 새 정상 데이터를 폴더로 추가하고 같은 명령으로 재학습할 수 있어야 한다.
- 실시간: MQTT 수신 record로 공정 구간을 timestamp 기준으로 잘라, 공정 끝 + 데이터 도착 후 판정.
- 검증 명령: 정상 run 하나씩 빼기(leave-one-run-out) 오탐 수와 이상 run 검출 수를 표로 출력.
- 재생 명령: 기록 JSON을 실시간 경로(같은 검출기 코드)로 흘려 실제 알람 출력을 확인.

## 비목표

- 오탐 피드백(작업자가 오탐 표시) 기능. 오탐 정보를 받기 어려워 넣지 않는다(사용자 결정). 재학습으로 대응.
- GRU/deviation 경로, `resample_interval_ms` 등 기존 설정 변경. 검출기는 리샘플러를 거치지 않는다.
- 대기 중(공정 미운행) 축 건드림 감지. 별도 작업.
- studio 화면 반영. 발행 형식만 정하고 화면은 다음 작업.

## 반목표 (이렇게 되면 실패)

- 정상 사이클에서 알람이 난다.
- 데이터가 비었는데 조용히 "정상"으로 판정한다 → 반드시 `insufficient` 상태로 발행.
- torch/numpy가 없으면 동작하지 않는다 → 순수 Python(표준 라이브러리)으로 만든다(Jetson torch-free 구성 유지).

## 접근 (검토한 방법)

| 방법 | 내용 | 결정 |
|---|---|---|
| A. 공정 단위 검출기 신규 | 원본 10 ms를 공정 구간으로 모아 공정 끝에 판정. 기존 흐름과 독립 | **채택** (사용자 선택) |
| B. 리샘플러 10 ms + 뒤에 검출기 | 토픽 시각 맞춤 재사용. `max_lateness_ms` 1.5 s 이상 필요, GRU도 10 ms로 돌아 부하 증가 | 기각 |
| 신경망(GRU/AE)·Isolation Forest | 정상 30~60사이클로는 통계 방식만큼 구분 못 함 | 기각, 현장 데이터 쌓인 뒤 재검토 |

## 모델

공정 p(0, 4, 9)마다, 그 공정의 축 a(X, Z, CV)만:

1. **구간**: 공정 시작(ProcStart Up 상승) − 0.5 s ~ 시작 + (정상 공정 길이 중앙값) + 0.5 s, 10 ms 샘플.
2. **정렬**: 기준 위치 파형(정상 Pos 중앙값)과 제곱오차가 최소가 되도록 ±0.3 s 이동.
3. **요약 특징 9개**: Trq 평균, 이동 중(|Vel|>5) Trq 평균, Trq 최대/최소, Vel 최대/최소, Pos 최대/최소, 공정 길이.
   점수 = max_k |f_k − 평균_k| / max(표준편차_k, 하한_k). 하한 = [0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 0.05, 0.05, 0.05].
4. **순간 튐**: 시점별 Trq 정상 평균/표준편차(하한 0.15)로 z, 점수 = max |z|.
5. **임계값**: 정상 사이클 하나씩 빼기(leave-one-cycle-out) 점수의 최댓값 × 공정별 여유값.
6. **판정**: 요약 > 임계 또는 순간 튐 > 임계면 이상. 가장 크게 벗어난 특징 이름/시점을 함께 낸다.

여유값 초기값(현재 데이터 검증에서 정함, 에러 데이터를 보고 고른 값이라 새 데이터로 재확인 필요):

| 공정 | 요약 | 순간 튐 |
|---|---|---|
| 0 (X) | 1.5 | 1.7 |
| 4 (Z) | 1.5 | 1.1 |
| 9 (CV) | 1.5 | 1.2 |

학습 사이클 거르기: 공정이 끝나지 않은 사이클, 요약 특징이 다른 정상들의 중앙값에서 크게 벗어난
사이클(MAD 기준 robust z > 20, 예: CV가 0 mm에서 시작한 사이클)은 학습에서 빼고 목록을 출력한다.

## 설정 (설비 YAML에 추가)

```yaml
process_detector:
  publish_topic: jetson/nx5/process
  processes:
    - name: proc0
      state_tag: NX5_ProcStart:U0_ProcStart
      pos_tag: NX5_AxisData:AxX_Act_Pos
      vel_tag: NX5_AxisData:AxX_Act_Vel
      trq_tag: NX5_AxisData:AxX_Act_Trq
      label_column: 공정0
      margin_summary: 1.5
      margin_spike: 1.7
    # proc4(Z, 1.5/1.1), proc9(CV, 1.5/1.2) 동일 형식
  pad_s: 0.5
  align_s: 0.3
  wait_timeout_s: 5.0
```

`process_detector`가 없으면 기존 동작 그대로. 새 MQTT 토픽(`jetson/nx5/process`)은 LLM Project와
공유하는 브로커에 생기므로 JETSON_SHARED.md 7절에 알린다(배포 시).

## 정상 기준 파일

`<model_dir>/<equipment_id>.procmodel.json`: 공정별 구간 길이, 정렬 기준 Pos 파형, Trq 평균/표준편차 파형,
특징 평균/표준편차/하한, 임계값(여유 곱하기 전), 학습 run 목록·사이클 수·제외 사이클, 만든 시각.
여유값은 파일이 아니라 설정에서 읽는다(재학습 없이 조정 가능).

## 실시간 동작

- MQTT 수신 record(모든 토픽)를 검출기에 넘긴다. 검출기는 공정마다:
  - state_tag 값 변화로 시작/끝 시각을 찾는다(timestamp 기준).
  - 해당 축 3개 태그 샘플을 timestamp 순으로 버퍼링, 같은 timestamp 중복은 버린다.
  - 공정 끝을 본 뒤, 축 데이터 timestamp가 끝 + pad + align을 넘으면 구간을 잘라 판정.
  - wait_timeout_s 안에 데이터가 안 차거나 구간 안에 30 ms 넘는 빈틈이 있으면 `insufficient` 발행.
  - 판정이 끝난 구간 이전 데이터는 버린다(메모리 제한).
- 판정은 MQTT 스레드를 막지 않도록 별도 작업 스레드(큐)에서 한다.
- 정상 기준 파일이 없으면 판정 없이 `untrained` 상태를 한 번 로그로 남긴다.

발행 레코드(공정 판정 1건 = 메시지 1개):

```json
{"records": [{"timestamp": "<공정 끝 DX1 시각>", "jetson:process": "proc4",
  "jetson:proc_start": "...", "jetson:status": "ok|insufficient",
  "jetson:alarm": false, "jetson:summary_ratio": 0.62, "jetson:spike_ratio": 0.71,
  "jetson:top_feature": "trq_max", "jetson:top_time_s": 8.47}]}
```

ratio = 점수 / (임계 × 여유). 1 넘으면 알람.

## 명령

- `jetson-procmodel train --config X.yaml --labels JSONData정보.xlsx --data-root JSONData --model-dir models`
- `jetson-procmodel validate` (같은 인자): 공정별 leave-one-run-out 오탐, 이상 run 검출 표.
- `jetson-procmodel replay --config X.yaml --model-dir models --run-dir JSONData/run9_zerror_2`:
  기록 JSON을 메시지 단위로 timestamp 순으로 흘려 실시간 검출기 출력(발행할 레코드)을 표로 출력.
- 실시간: 기존 `jetson-app` 기동 시 설정에 `process_detector`가 있으면 함께 동작.

라벨 표: 첫 열 run 폴더 이름, 열 머리 `공정0/공정4/공정9`, 값 `정상`/`이상`/`미진행`.
`정상`인 (run, 공정)만 그 공정 학습에 쓰고, `이상`은 validate에서 검출 대상으로 쓴다.

## 구현 측 결정 (Claude 판단)

- 순수 Python(statistics, bisect). 정렬 탐색은 공정 4(1,424샘플 × 61이동)에서도 수십 ms.
- 오프라인 학습/검증/재생과 실시간이 같은 특징·점수 함수를 쓴다(결과 불일치 방지).
- 기록 JSON 읽기는 수집 도구 형식(한 줄 = 한 메시지 `{"records": [...]}`), timestamp 나노초는 6자리로 자른다.
- 오프라인 스크립트(scratchpad `stat_loro.py`)와 같은 데이터에서 같은 결과가 나오는지 테스트로 확인한다.
