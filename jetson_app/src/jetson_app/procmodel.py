"""공정 단위 통계 정상 모델 (torch/numpy 없이 순수 Python).

공정 하나(그 공정의 축 Pos/Vel/Trq, 10 ms 원본)를 정상 사이클들과 비교한다.
- 구간: 공정 시작 - pad ~ 시작 + 정상 공정 길이 중앙값 + pad
- 정렬: 정상 Pos 기준 파형과 제곱오차가 최소가 되게 ±align 이동
- 요약 점수: 특징 9개의 |f - 평균| / max(표준편차, 하한) 최댓값
- 순간 튐 점수: 시점별 Trq |z|(표준편차 하한 0.15) 최댓값
- 임계값: 정상 사이클 하나씩 빼기 점수의 최댓값 (여유값은 설정에서 곱한다)
오프라인(학습/검증/재생)과 실시간 검출기가 이 모듈의 같은 함수를 쓴다.
"""
from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Sequence

SAMPLE_NS = 10_000_000          # 10 ms
MAX_GAP_NS = 30_000_000         # 이보다 긴 빈틈이 구간 안에 있으면 판정하지 않는다
MOVE_VEL = 5.0                  # |Vel|이 이보다 크면 '이동 중'
FEATURE_NAMES = ("trq_mean", "trq_moving", "trq_max", "trq_min", "vel_max", "vel_min",
                 "pos_max", "pos_min", "duration")
FEATURE_FLOOR = (0.1, 0.1, 0.3, 0.3, 1.0, 1.0, 0.05, 0.05, 0.05)
TRQ_STD_FLOOR = 0.15
EXCLUDE_ROBUST_Z = 20.0
MODEL_VERSION = 1


@dataclass
class AxisSeries:
    """한 축의 시간순 샘플(같은 timestamp는 하나만)."""

    times_ns: list
    pos: list
    vel: list
    trq: list


@dataclass(frozen=True)
class Cycle:
    """학습/검증용 공정 구간 하나. series는 그 run의 축 전체 시리즈(참조)."""

    run: str
    n: int
    start_ns: int
    duration_s: float
    series: AxisSeries


@dataclass(frozen=True)
class Score:
    summary: float
    spike: float
    top_feature: str
    top_time_s: float


@dataclass
class ProcessModel:
    name: str
    length: int          # 정렬 후 구간 샘플 수 L
    pad: int             # 공정 시작 앞 샘플 수 M
    align: int           # 정렬 최대 이동 샘플 수 A
    ref_pos: list
    trq_mean: list
    trq_std: list
    feat_mean: list
    feat_std: list
    thr_summary: float
    thr_spike: float
    train_runs: list = field(default_factory=list)
    n_cycles: int = 0
    excluded: list = field(default_factory=list)
    created: str = ""

    @property
    def raw_length(self) -> int:
        return self.length + 2 * self.align


def cut_raw(series: AxisSeries, start_ns: int, n_pre: int, n_total: int):
    """start_ns 이상인 첫 샘플을 기준으로 앞 n_pre개부터 n_total개를 자른다.
    샘플이 모자라거나 30 ms 넘는 빈틈이 있으면 None."""
    i0 = bisect_left(series.times_ns, start_ns) - n_pre
    i1 = i0 + n_total
    if i0 < 0 or i1 > len(series.times_ns):
        return None
    t = series.times_ns
    for k in range(i0 + 1, i1):
        if t[k] - t[k - 1] > MAX_GAP_NS:
            return None
    return series.pos[i0:i1], series.vel[i0:i1], series.trq[i0:i1]


def align(ref_pos: Sequence[float], raw, max_shift: int):
    """raw(길이 L+2A)에서 ref_pos(길이 L)와 Pos 제곱오차가 최소인 L 구간을 고른다."""
    pos, vel, trq = raw
    L = len(ref_pos)
    best, best_s = None, 0
    for s in range(2 * max_shift + 1):
        d = 0.0
        for a, b in zip(pos[s:s + L], ref_pos):
            d += (a - b) * (a - b)
        if best is None or d < best:
            best, best_s = d, s
    s = best_s
    return pos[s:s + L], vel[s:s + L], trq[s:s + L]


def features(pos, vel, trq, duration_s: float) -> list:
    moving = [t for t, v in zip(trq, vel) if abs(v) > MOVE_VEL]
    mean_trq = sum(trq) / len(trq)
    return [mean_trq, (sum(moving) / len(moving)) if moving else mean_trq, max(trq), min(trq),
            max(vel), min(vel), max(pos), min(pos), duration_s]


def _mean_std(rows: list) -> tuple:
    """열별 평균과 표본표준편차(ddof=1)."""
    n = len(rows)
    cols = list(zip(*rows))
    means = [sum(c) / n for c in cols]
    stds = [math.sqrt(sum((x - m) ** 2 for x in c) / (n - 1)) if n > 1 else 0.0 for c, m in zip(cols, means)]
    return means, stds


def _summary(f, fm, fs) -> tuple:
    zs = [abs(a - m) / max(s, fl) for a, m, s, fl in zip(f, fm, fs, FEATURE_FLOOR)]
    k = max(range(len(zs)), key=zs.__getitem__)
    return zs[k], k


def _spike(trq, tm, ts) -> tuple:
    best, bi = -1.0, 0
    for i, (a, m, s) in enumerate(zip(trq, tm, ts)):
        z = abs(a - m) / max(s, TRQ_STD_FLOOR)
        if z > best:
            best, bi = z, i
    return best, bi


def score(model: ProcessModel, raw, duration_s: float) -> Score:
    """raw = cut_raw(..., n_pre=pad+align, n_total=raw_length) 결과."""
    pos, vel, trq = align(model.ref_pos, raw, model.align)
    f = features(pos, vel, trq, duration_s)
    sm, k = _summary(f, model.feat_mean, model.feat_std)
    sp, i = _spike(trq, model.trq_mean, model.trq_std)
    if sm / model.thr_summary >= sp / model.thr_spike:
        return Score(sm, sp, FEATURE_NAMES[k], (i - model.pad) / 100)
    return Score(sm, sp, "trq_spike", (i - model.pad) / 100)


def _robust_outliers(rows: list) -> list:
    """요약 특징 중 하나라도 robust z(중앙값/MAD) > 20인 행 번호."""
    cols = list(zip(*rows))
    meds = [median(c) for c in cols]
    mads = [median(abs(x - m) for x in c) * 1.4826 for c, m in zip(cols, meds)]
    bad = []
    for j, r in enumerate(rows):
        if any(abs(x - m) / max(s, fl) > EXCLUDE_ROBUST_Z for x, m, s, fl in zip(r, meds, mads, FEATURE_FLOOR)):
            bad.append(j)
    return bad


def train_process(name: str, cycles: Sequence[Cycle], pad_s: float, align_s: float) -> ProcessModel:
    """정상 사이클로 공정 모델을 만든다. 모자란/빈틈 있는 사이클과 극단 이상치는 제외하고 기록한다."""
    if len(cycles) < 3:
        raise ValueError(f"{name}: 학습할 정상 사이클이 {len(cycles)}개뿐입니다(최소 3개)")
    M, A = round(pad_s * 100), round(align_s * 100)
    L = round(median(c.duration_s for c in cycles) * 100) + 2 * M
    excluded = []
    raws, kept = [], []
    for c in cycles:
        raw = cut_raw(c.series, c.start_ns, M + A, L + 2 * A)
        if raw is None:
            excluded.append(f"{c.run}#{c.n}: 데이터 부족/빈틈")
            continue
        raws.append(raw)
        kept.append(c)
    if len(raws) < 3:
        raise ValueError(f"{name}: 구간을 자를 수 있는 정상 사이클이 {len(raws)}개뿐입니다")
    ref = [median(col) for col in zip(*(r[0][A:A + L] for r in raws))]
    wins = [align(ref, r, A) for r in raws]
    feats = [features(*w, c.duration_s) for w, c in zip(wins, kept)]
    for j in reversed(_robust_outliers(feats)):
        excluded.append(f"{kept[j].run}#{kept[j].n}: 정상 분포에서 크게 벗어남(robust z>{EXCLUDE_ROBUST_Z:g})")
        del wins[j], feats[j], kept[j]
    if len(wins) < 3:
        raise ValueError(f"{name}: 이상치를 뺀 정상 사이클이 {len(wins)}개뿐입니다")
    n = len(wins)
    fm, fs = _mean_std(feats)
    tm, ts = _mean_std([w[2] for w in wins])
    # 정상 사이클 하나씩 빼기 점수(합/제곱합으로 빠르게)
    f_sum = [m * n for m in fm]
    f_sq = [sum(r[k] ** 2 for r in feats) for k in range(len(fm))]
    t_sum = [m * n for m in tm]
    t_sq = [sum(w[2][i] ** 2 for w in wins) for i in range(L)]

    def loo(values, sums, sqs):
        out_m, out_s = [], []
        for x, s1, s2 in zip(values, sums, sqs):
            m = (s1 - x) / (n - 1)
            var = (s2 - x * x - (n - 1) * m * m) / (n - 2) if n > 2 else 0.0
            out_m.append(m)
            out_s.append(math.sqrt(max(var, 0.0)))
        return out_m, out_s

    thr_f = thr_s = 0.0
    for f, w in zip(feats, wins):
        m1, s1 = loo(f, f_sum, f_sq)
        m2, s2 = loo(w[2], t_sum, t_sq)
        thr_f = max(thr_f, _summary(f, m1, s1)[0])
        thr_s = max(thr_s, _spike(w[2], m2, s2)[0])
    return ProcessModel(
        name=name, length=L, pad=M, align=A, ref_pos=ref, trq_mean=tm, trq_std=ts, feat_mean=fm, feat_std=fs,
        thr_summary=thr_f, thr_spike=thr_s, train_runs=sorted({c.run for c in kept}), n_cycles=n,
        excluded=excluded, created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def save_models(path, models: dict) -> None:
    data = {"version": MODEL_VERSION, "processes": {k: asdict(m) for k, m in models.items()}}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_models(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != MODEL_VERSION:
        raise ValueError(f"정상 기준 파일 버전이 다릅니다: {data.get('version')} (필요: {MODEL_VERSION})")
    return {k: ProcessModel(**v) for k, v in data["processes"].items()}


def model_path(model_dir, equipment_id: str) -> Path:
    return Path(model_dir) / f"{equipment_id}.procmodel.json"
