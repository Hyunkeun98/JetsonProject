"""실시간 공정 단위 검출기: MQTT record를 받아 공정이 끝날 때마다 통계 정상 모델로 판정한다.

- 공정 시작/끝은 state_tag 값 변화의 timestamp(DX1 시각)로 찾는다.
- 축 데이터(AxisData)는 약 1초 묶음으로 늦게 오므로, 구간 끝(+pad+align)까지 축 데이터가 쌓이면 판정한다.
- 구간 끝 + wait_timeout_s가 지나도(공정 신호 시각 기준) 축 데이터가 안 차거나, 구간 안에 빈틈이 있으면
  'insufficient'로 발행한다(조용히 정상으로 보지 않는다).
- 첫 수신이 공정 도중이면 그 공정은 시작을 못 봤으므로 판정하지 않는다.
"""
from __future__ import annotations

import queue
import threading
from bisect import bisect_left
from typing import Callable

from .config import ProcessDetectorConfig, ProcessSpec
from .mqtt_subscriber import Record
from .procmodel import SAMPLE_NS, AxisSeries, ProcessModel, cut_raw, score
from .timeparse import format_epoch_ns

_KEEP_EXTRA = 20  # 정리할 때 구간 앞에 더 남길 샘플 수


class _ProcState:
    def __init__(self, spec: ProcessSpec, model: ProcessModel | None, config: ProcessDetectorConfig):
        self.spec, self.model, self.config = spec, model, config
        self.series = AxisSeries([], [], [], [])
        self.prev_on: bool | None = None
        self.state_ns = -1           # 마지막으로 본 공정 신호 timestamp
        self.pending: list = []      # [start_ns, end_ns | None]
        self.warned = False

    # --- 입력 ---
    def add(self, r: Record) -> list:
        tag = self.spec.state_tag
        if tag in r.values and r.epoch_ns > self.state_ns:
            on = bool(r.values[tag])
            if self.prev_on is not None and on and not self.prev_on:
                if self.pending and self.pending[-1][1] is None:
                    self.pending.pop()  # 끝 신호를 못 받은 이전 공정은 버린다(판정 대기열이 막히지 않게)
                self.pending.append([r.epoch_ns, None])
            elif self.prev_on is not None and not on and self.prev_on:
                if self.pending and self.pending[-1][1] is None:
                    self.pending[-1][1] = r.epoch_ns
            self.prev_on, self.state_ns = on, r.epoch_ns
        if all(t in r.values for t in self.spec.axis_tags):
            self._insert(r)
        out = self._evaluate()
        self._prune()
        return out

    def _insert(self, r: Record) -> None:
        s = self.series
        i = bisect_left(s.times_ns, r.epoch_ns)
        if i < len(s.times_ns) and s.times_ns[i] == r.epoch_ns:
            return  # 같은 timestamp 중복 수신
        v = r.values
        s.times_ns.insert(i, r.epoch_ns)
        s.pos.insert(i, float(v[self.spec.pos_tag]))
        s.vel.insert(i, float(v[self.spec.vel_tag]))
        s.trq.insert(i, float(v[self.spec.trq_tag]))

    # --- 판정 ---
    def _evaluate(self) -> list:
        out = []
        m = self.model
        while self.pending and self.pending[0][1] is not None:
            start, end = self.pending[0]
            if m is None:
                if not self.warned:
                    print(f"[process_detector] {self.spec.name}: 정상 기준 파일이 없어 판정하지 않습니다 (jetson-procmodel train)")
                    self.warned = True
                self.pending.pop(0)
                continue
            body = (m.length - 2 * m.pad) * SAMPLE_NS
            need = max(end, start + body) + (m.pad + m.align) * SAMPLE_NS
            latest = self.series.times_ns[-1] if self.series.times_ns else -1
            duration = (end - start) / 1e9
            if latest >= need:
                raw = cut_raw(self.series, start, m.pad + m.align, m.raw_length)
                out.append(self._result(start, end, raw, duration, "축 데이터 빈틈(30 ms 초과) 또는 부족"))
            elif self.state_ns > need + self.config.wait_timeout_s * 1e9:
                out.append(self._result(start, end, None, duration,
                                        f"공정 끝 {self.config.wait_timeout_s:g}초 뒤까지 축 데이터가 오지 않음"))
            else:
                break
            self.pending.pop(0)
        return out

    def _result(self, start: int, end: int, raw, duration: float, reason: str) -> dict:
        rec = {"timestamp": format_epoch_ns(end), "jetson:process": self.spec.name,
               "jetson:proc_start": format_epoch_ns(start), "jetson:duration_s": round(duration, 3)}
        if raw is None:
            rec.update({"jetson:status": "insufficient", "jetson:alarm": False, "jetson:reason": reason})
            return rec
        m, sp = self.model, self.spec
        sc = score(m, raw, duration)
        rs = sc.summary / (m.thr_summary * sp.margin_summary)
        rk = sc.spike / (m.thr_spike * sp.margin_spike)
        rec.update({"jetson:status": "ok", "jetson:alarm": rs > 1 or rk > 1,
                    "jetson:summary_ratio": round(rs, 3), "jetson:spike_ratio": round(rk, 3),
                    "jetson:top_feature": sc.top_feature, "jetson:top_time_s": round(sc.top_time_s, 2)})
        return rec

    def _prune(self) -> None:
        m, s = self.model, self.series
        if m is None or not s.times_ns:
            if m is None:
                s.times_ns.clear(); s.pos.clear(); s.vel.clear(); s.trq.clear()
            return
        anchor = min([p[0] for p in self.pending] + [self.state_ns if self.state_ns >= 0 else s.times_ns[-1]])
        cutoff = anchor - (m.pad + m.align + _KEEP_EXTRA) * SAMPLE_NS
        k = bisect_left(s.times_ns, cutoff)
        if k > 0:
            del s.times_ns[:k], s.pos[:k], s.vel[:k], s.trq[:k]


class ProcessDetector:
    """공정마다 독립 상태. add()는 이번 record로 판정이 끝난 공정들의 발행 레코드(dict) 목록을 돌려준다."""

    def __init__(self, config: ProcessDetectorConfig, models: dict):
        self.states = [_ProcState(p, models.get(p.name), config) for p in config.processes]

    def add(self, record: Record) -> list:
        out = []
        for st in self.states:
            out.extend(st.add(record))
        return out


class ProcessDetectorWorker:
    """MQTT 스레드를 막지 않도록 record를 큐에 받아 별도 스레드에서 판정·발행한다."""

    _STOP = object()

    def __init__(self, detector: ProcessDetector, publish: Callable[[dict], None]):
        self._detector, self._publish = detector, publish
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="process-detector", daemon=True)
        self._thread.start()

    def submit(self, record: Record) -> None:
        self._queue.put(record)

    def stop(self, timeout: float = 5.0) -> None:
        self._queue.put(self._STOP)
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._STOP:
                return
            try:
                for rec in self._detector.add(item):
                    self._publish(rec)
            except Exception as e:  # 한 record의 오류로 검출기 스레드가 죽지 않게 한다
                print(f"[process_detector] 처리 오류: {e!r}")
