"""기록된 DX1 JSON 폴더(수집 도구 형식)와 공정별 정상/이상 라벨 표 읽기.

폴더 안 `DX_*.json`: 한 줄 = MQTT 메시지 하나 `{"records": [{"timestamp": ..., 태그: 값, ...}, ...]}`.
"""
from __future__ import annotations

import csv
import json
from bisect import bisect_left
from pathlib import Path
from typing import Iterable

from .config import ProcessSpec
from .mqtt_subscriber import Record
from .procmodel import AxisSeries, Cycle
from .timeparse import parse_dx1_timestamp

LABEL_NORMAL = "정상"
LABEL_ABNORMAL = "이상"
# 라벨 표의 선택 열: 그 run에서 학습·검증에 쓰지 않을 사이클 번호(예: "1" 또는 "1,10").
# 번호는 그 run에서 몇 번째 공정인지(기록이 첫 사이클 전에 시작됐다면 사이클 번호와 같다).
EXCLUDE_COLUMNS = ("학습 제외", "학습제외")


def excluded_cycles(label_row: dict) -> set:
    for col in EXCLUDE_COLUMNS:
        text = label_row.get(col)
        if text:
            out = set()
            for part in str(text).replace(";", ",").split(","):
                part = part.strip()
                if part:
                    try:
                        out.add(int(float(part)))
                    except ValueError:
                        raise ValueError(f"'{col}' 열의 값 '{text}'를 사이클 번호로 읽을 수 없습니다") from None
            return out
    return set()


def read_messages(run_dir, tags: Iterable[str]) -> list:
    """폴더의 모든 DX_*.json 메시지를 읽어 '도착 순서'(메시지 안 가장 늦은 timestamp)로 정렬해 돌려준다.
    각 메시지는 Record 리스트이고, 값은 tags에 든 것만 남긴다(값이 하나도 없는 record는 버림)."""
    tag_set = set(tags)
    files = sorted(Path(run_dir).glob("DX_*.json"))
    if not files:
        raise FileNotFoundError(f"{run_dir}: DX_*.json 파일이 없습니다")
    messages = []
    for path in files:
        with open(path, "rb") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                recs = []
                for raw in data.get("records", []) if isinstance(data, dict) else []:
                    if not isinstance(raw, dict):
                        continue
                    values = {k: v for k, v in raw.items() if k in tag_set}
                    ns = parse_dx1_timestamp(raw.get("timestamp"))
                    if values and ns is not None:
                        recs.append(Record(timestamp=raw["timestamp"], values=values, epoch_ns=ns))
                if recs:
                    messages.append(recs)
    messages.sort(key=lambda m: max(r.epoch_ns for r in m))
    return messages


def _sorted_unique(records: Iterable[Record], need: tuple) -> list:
    seen, out = set(), []
    for r in sorted((r for r in records if all(t in r.values for t in need)), key=lambda r: r.epoch_ns):
        if r.epoch_ns not in seen:
            seen.add(r.epoch_ns)
            out.append(r)
    return out


def series_for(records: Iterable[Record], spec: ProcessSpec) -> AxisSeries:
    rs = _sorted_unique(records, spec.axis_tags)
    return AxisSeries([r.epoch_ns for r in rs], [float(r.values[spec.pos_tag]) for r in rs],
                      [float(r.values[spec.vel_tag]) for r in rs], [float(r.values[spec.trq_tag]) for r in rs])


def intervals_for(records: Iterable[Record], state_tag: str) -> list:
    """state_tag가 0→참으로 바뀐 시각과 다시 0이 된 시각. 끝을 못 본 공정은 (start, None).
    첫 record부터 참이면(공정 도중에 기록 시작) 그 공정은 시작을 못 봤으므로 넣지 않는다."""
    return _intervals((r.epoch_ns, bool(r.values[state_tag])) for r in _sorted_unique(records, (state_tag,)))


def _intervals(pairs) -> list:
    """시간순 (ns, on) 열에서 (시작, 끝|None) 구간."""
    out, start, prev = [], None, None
    for ns, on in pairs:
        if prev is not None and on and not prev:
            start = ns
        elif prev is not None and not on and prev and start is not None:
            out.append((start, ns))
            start = None
        prev = on
    if start is not None:
        out.append((start, None))
    return out


_SLICE_MARGIN_NS = 3_000_000_000  # 사이클 구간 앞뒤로 남길 축 데이터(정렬·pad보다 넉넉히)


def _slice(series: AxisSeries, a_ns: int, b_ns: int) -> AxisSeries:
    i, j = bisect_left(series.times_ns, a_ns), bisect_left(series.times_ns, b_ns)
    return AxisSeries(series.times_ns[i:j], series.pos[i:j], series.vel[i:j], series.trq[i:j])


def _make_cycles(run: str, series: AxisSeries, intervals: list) -> list:
    """끝까지 기록된 공정 구간을 Cycle로(축 데이터는 그 구간 주변만 잘라 둔다). n은 몇 번째 공정인지(1부터)."""
    return [Cycle(run, i + 1, s, (e - s) / 1e9, _slice(series, s - _SLICE_MARGIN_NS, e + _SLICE_MARGIN_NS))
            for i, (s, e) in enumerate(intervals) if e is not None]


def cycles_for(run: str, records: list, spec: ProcessSpec) -> list:
    return _make_cycles(run, series_for(records, spec), intervals_for(records, spec.state_tag))


def load_run_cycles(run: str, run_dir, specs) -> dict:
    """run 폴더를 한 번 훑어 공정(spec)마다 Cycle 목록을 만든다. Record 객체를 만들지 않아 메모리를 적게 쓴다.
    -> {spec.name: [Cycle, ...]}"""
    files = sorted(Path(run_dir).glob("DX_*.json"))
    if not files:
        raise FileNotFoundError(f"{run_dir}: DX_*.json 파일이 없습니다")
    axis_tags = {s.name: s.axis_tags for s in specs}
    axis = {s.name: {} for s in specs}      # ns -> (pos, vel, trq)
    state = {s.name: {} for s in specs}     # ns -> on
    needles = {t.encode() for s in specs for t in (s.state_tag,) + s.axis_tags}
    for path in files:
        with open(path, "rb") as fh:
            first = fh.readline()
            if not any(n in first for n in needles):
                continue  # 필요한 태그가 없는 토픽 파일(예: SenData)은 건너뛴다
            fh.seek(0)
            for line in fh:
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                for raw in data.get("records", []) if isinstance(data, dict) else []:
                    if not isinstance(raw, dict):
                        continue
                    ns = None
                    for s in specs:
                        p, v, t = axis_tags[s.name]
                        has_axis = p in raw and v in raw and t in raw
                        has_state = s.state_tag in raw
                        if not (has_axis or has_state):
                            continue
                        if ns is None:
                            ns = parse_dx1_timestamp(raw.get("timestamp"))
                            if ns is None:
                                break
                        if has_axis:
                            axis[s.name].setdefault(ns, (float(raw[p]), float(raw[v]), float(raw[t])))
                        if has_state:
                            state[s.name].setdefault(ns, bool(raw[s.state_tag]))
    out = {}
    for s in specs:
        keys = sorted(axis[s.name])
        vals = [axis[s.name][k] for k in keys]
        series = AxisSeries(keys, [v[0] for v in vals], [v[1] for v in vals], [v[2] for v in vals])
        intervals = _intervals(sorted(state[s.name].items()))
        out[s.name] = _make_cycles(run, series, intervals)
    return out


def read_labels(path) -> dict:
    """라벨 표: 첫 열 run 폴더 이름, 머리 행에 공정 열(예: 공정0/공정4/공정9), 값 정상/이상/미진행.
    .xlsx(openpyxl 필요) 또는 .csv(UTF-8). -> {run: {열 이름: 값}}"""
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl
        except ImportError as e:
            raise RuntimeError("xlsx 라벨 표를 읽으려면 openpyxl이 필요합니다 (uv sync --extra tools)") from e
        ws = openpyxl.load_workbook(p, data_only=True, read_only=True).worksheets[0]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    else:
        with open(p, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
    rows = [r for r in rows if any(c not in (None, "") for c in r)]
    if not rows:
        raise ValueError(f"{path}: 비어 있는 라벨 표입니다")
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    out = {}
    for r in rows[1:]:
        if r[0] in (None, ""):
            continue
        out[str(r[0]).strip()] = {h: str(v).strip() for h, v in zip(header[1:], r[1:]) if h and v not in (None, "")}
    return out
