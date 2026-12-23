"""jetson-procmodel: 공정 단위 통계 정상 모델의 학습(train), 검증(validate), 기록 재생(replay).

  train    라벨 표에서 '정상'인 (run, 공정)으로 정상 기준 파일을 만든다.
  validate 공정마다 정상 run을 하나씩 빼고 학습해 뺀 run의 오탐을 세고, '이상' run 검출을 센다.
  replay   기록 폴더를 메시지 도착 순서로 실시간 검출기에 흘려 발행될 판정을 출력한다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, ProcessSpec, load_equipment_config
from .procdata import (
    LABEL_ABNORMAL, LABEL_NORMAL, excluded_cycles, load_run_cycles, read_labels, read_messages,
)
from .process_detector import ProcessDetector
from .procmodel import cut_raw, load_models, model_path, save_models, score, train_process


def judge(model, spec: ProcessSpec, cycle):
    """-> (alarm | None(데이터 부족), summary_ratio, spike_ratio, top_feature, top_time_s)"""
    raw = cut_raw(cycle.series, cycle.start_ns, model.pad + model.align, model.raw_length)
    if raw is None:
        return None, 0.0, 0.0, "", 0.0
    sc = score(model, raw, cycle.duration_s)
    rs = sc.summary / (model.thr_summary * spec.margin_summary)
    rk = sc.spike / (model.thr_spike * spec.margin_spike)
    return rs > 1 or rk > 1, rs, rk, sc.top_feature, sc.top_time_s


class _Data:
    """run 폴더별 Cycle을 한 번만 읽어 둔다."""

    def __init__(self, root: Path, specs, labels: dict):
        self.root, self.specs, self.cache = root, specs, {}
        self.excluded = {run: excluded_cycles(lab) for run, lab in labels.items()}

    def runs_with(self, labels: dict, column: str, value: str) -> list:
        out = []
        for run, lab in labels.items():
            if lab.get(column) != value:
                continue
            if not (self.root / run).is_dir():
                print(f"  경고: 라벨 표의 '{run}' 폴더가 {self.root}에 없어 건너뜁니다")
                continue
            out.append(run)
        return out

    def cycles(self, run: str, name: str) -> list:
        """라벨 표 '학습 제외' 열의 사이클을 뺀 Cycle 목록."""
        if run not in self.cache:
            print(f"  읽는 중: {run}", flush=True)
            self.cache[run] = load_run_cycles(run, self.root / run, self.specs)
        skip = self.excluded.get(run, set())
        return [c for c in self.cache[run][name] if c.n not in skip]


def _setup(args):
    cfg = load_equipment_config(args.config)
    if cfg.process_detector is None:
        raise ConfigError(f"{args.config}: process_detector 절이 없습니다")
    return cfg, cfg.process_detector


def _train_one(pd, spec, data: _Data, labels: dict, holdout: str | None = None):
    runs = [r for r in data.runs_with(labels, spec.label_column, LABEL_NORMAL) if r != holdout]
    cycles = [c for r in runs for c in data.cycles(r, spec.name)]
    return train_process(spec.name, cycles, pd.pad_s, pd.align_s)


def _train_all(pd, data: _Data, labels: dict) -> dict:
    return {spec.name: _train_one(pd, spec, data, labels) for spec in pd.processes}


def cmd_train(args) -> int:
    cfg, pd = _setup(args)
    labels = read_labels(args.labels)
    data = _Data(Path(args.data_root), pd.processes, labels)
    models = _train_all(pd, data, labels)
    out = model_path(args.model_dir, cfg.equipment_id)
    save_models(out, models)
    for spec in pd.processes:
        m = models[spec.name]
        print(f"\n[{spec.name}] 정상 {m.n_cycles}사이클 ({', '.join(m.train_runs)}), 구간 {m.length / 100:.2f}s")
        print(f"  임계값: 요약 {m.thr_summary:.2f} x 여유 {spec.margin_summary:g}, "
              f"순간 튐 {m.thr_spike:.2f} x 여유 {spec.margin_spike:g}")
        for e in m.excluded:
            print(f"  학습 제외: {e}")
    print(f"\n저장: {out}")
    return 0


def cmd_validate(args) -> int:
    cfg, pd = _setup(args)
    labels = read_labels(args.labels)
    data = _Data(Path(args.data_root), pd.processes, labels)
    full = _train_all(pd, data, labels)
    total_fa = total_miss = 0
    for spec in pd.processes:
        m = full[spec.name]
        normal_runs = data.runs_with(labels, spec.label_column, LABEL_NORMAL)
        abnormal_runs = data.runs_with(labels, spec.label_column, LABEL_ABNORMAL)
        skip = {e.split(":")[0] for e in m.excluded}
        print(f"\n===== {spec.name} (여유 요약 {spec.margin_summary:g} / 순간 튐 {spec.margin_spike:g}) =====")
        fa, n_checked, worst = [], 0, (0.0, 0.0)
        for run in normal_runs:
            mh = _train_one(pd, spec, data, labels, holdout=run) if len(normal_runs) > 1 else m
            for c in data.cycles(run, spec.name):
                if f"{c.run}#{c.n}" in skip:
                    continue
                alarm, rs, rk, top, t = judge(mh, spec, c)
                n_checked += 1
                worst = (max(worst[0], rs), max(worst[1], rk))
                if alarm is None:
                    fa.append(f"{c.run}#{c.n}: 데이터 부족")
                elif alarm:
                    fa.append(f"{c.run}#{c.n}: 요약 {rs:.2f} / 순간 튐 {rk:.2f} [{top} {t:+.2f}s]")
        print(f"-- 정상(해당 run을 뺀 모델로 판정): 오탐 {len(fa)}/{n_checked}, "
              f"가장 높은 비율 요약 {worst[0]:.2f} / 순간 튐 {worst[1]:.2f}")
        for f in fa:
            print(f"   오탐 {f}")
        if skip:
            print(f"   (학습 제외 사이클은 세지 않음: {', '.join(sorted(skip))})")
        hits, n_err, low = 0, 0, None
        for run in abnormal_runs:
            for c in data.cycles(run, spec.name):
                alarm, rs, rk, top, t = judge(m, spec, c)
                n_err += 1
                hits += bool(alarm)
                best = max(rs, rk)
                low = best if low is None else min(low, best)
                mark = "검출" if alarm else ("데이터 부족" if alarm is None else "놓침")
                print(f"   {mark} {c.run}#{c.n}: 요약 {rs:.2f} / 순간 튐 {rk:.2f} [{top} {t:+.2f}s]")
        print(f"-- 이상: 검출 {hits}/{n_err}" + (f", 가장 낮은 비율 {low:.2f}" if low is not None else ""))
        total_fa += len(fa)
        total_miss += n_err - hits
    print(f"\n합계: 오탐 {total_fa}건, 놓침 {total_miss}건")
    return 0


def cmd_replay(args) -> int:
    cfg, pd = _setup(args)
    models = load_models(model_path(args.model_dir, cfg.equipment_id))
    det = ProcessDetector(pd, models)
    n = alarms = 0
    for msg in read_messages(args.run_dir, pd.tags):
        for r in msg:
            for rec in det.add(r):
                n += 1
                if rec["jetson:status"] != "ok":
                    print(f"{rec['jetson:proc_start']}  {rec['jetson:process']:<6} 판정 불가: {rec['jetson:reason']}")
                    continue
                alarms += rec["jetson:alarm"]
                print(f"{rec['jetson:proc_start']}  {rec['jetson:process']:<6} "
                      f"{'알람' if rec['jetson:alarm'] else '정상'}  요약 {rec['jetson:summary_ratio']:.2f} "
                      f"순간 튐 {rec['jetson:spike_ratio']:.2f} [{rec['jetson:top_feature']} "
                      f"{rec['jetson:top_time_s']:+.2f}s]")
    print(f"\n판정 {n}건, 알람 {alarms}건")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jetson-procmodel", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--labels", required=True, help="공정별 정상/이상 표 (.xlsx 또는 .csv)")
        p.add_argument("--data-root", required=True, help="run 폴더들이 든 폴더 (예: JSONData)")
        if name == "train":
            p.add_argument("--model-dir", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--config", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--run-dir", required=True, help="재생할 기록 폴더 (DX_*.json)")
    args = ap.parse_args(argv)
    try:
        return {"train": cmd_train, "validate": cmd_validate, "replay": cmd_replay}[args.cmd](args)
    except (ConfigError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
