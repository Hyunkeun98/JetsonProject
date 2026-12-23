import pytest

from jetson_app.config import ProcessDetectorConfig, ProcessSpec
from jetson_app.mqtt_subscriber import Record
from jetson_app.process_detector import ProcessDetector
from jetson_app.procmodel import train_process

from test_procmodel import MS10, T0, cycles, make_series

SPEC = ProcessSpec("p", "S:on", "A:Pos", "A:Vel", "A:Trq", "c", 1.5, 1.5)
CFG = ProcessDetectorConfig("out/topic", (SPEC,), wait_timeout_s=2.0)


@pytest.fixture(scope="module")
def models():
    s, st = make_series()
    return {"p": train_process("p", cycles(s, st), 0.5, 0.3)}


def stream(series, starts, axis_lag_chunks=1, drop_axis=None, dup=False):
    """ProcStart는 50 ms마다 즉시, AxisData는 1 s 묶음을 1묶음 늦게 보낸 것처럼 record를 도착 순서로 만든다."""
    on = set()
    for s0 in starts:
        k0 = (s0 - T0) // MS10
        on.update(range(k0, k0 + 200))
    n = len(series.times_ns)
    events = []
    for k in range(0, n, 5):
        t = series.times_ns[k]
        events.append((t, Record("", {"S:on": int(k in on)}, t)))
    for c0 in range(0, n, 100):
        idx = [k for k in range(c0, min(n, c0 + 100)) if not (drop_axis and drop_axis[0] <= k < drop_axis[1])]
        if dup and c0 == 200:
            idx = idx + idx[:3]
        arrive = series.times_ns[min(n - 1, c0 + 100 * (1 + axis_lag_chunks) - 1)]
        for k in idx:
            events.append((arrive, Record("", {"A:Pos": series.pos[k], "A:Vel": series.vel[k],
                                                "A:Trq": series.trq[k]}, series.times_ns[k])))
    events.sort(key=lambda e: e[0])
    return [r for _, r in events]


def run(models, recs, cfg=CFG):
    det = ProcessDetector(cfg, models)
    out = []
    for r in recs:
        out.extend(det.add(r))
    return det, out


def test_normal_process_ok(models):
    s, st = make_series(n_cycles=3, seed=11)
    _, out = run(models, stream(s, st))
    # 첫 사이클은 기록 시작 직후라 시작 전 구간이 짧아도 ok여야 한다(시작 1 s 앞부터 데이터 있음)
    assert [o["jetson:status"] for o in out] == ["ok", "ok", "ok"]
    assert not any(o["jetson:alarm"] for o in out)
    assert out[0]["jetson:process"] == "p" and abs(out[0]["jetson:duration_s"] - 2.0) < 0.02


def test_abnormal_process_alarms(models):
    s, st = make_series(n_cycles=2, seed=12, trq_offset={1: 3.0})
    _, out = run(models, stream(s, st))
    assert [o["jetson:alarm"] for o in out] == [False, True]
    assert out[1]["jetson:summary_ratio"] > 1


def test_duplicate_records_ignored(models):
    s, st = make_series(n_cycles=2, seed=13)
    _, out = run(models, stream(s, st, dup=True))
    assert [o["jetson:status"] for o in out] == ["ok", "ok"]


def test_gap_publishes_insufficient(models):
    s, st = make_series(n_cycles=2, seed=14)
    k0 = (st[1] - T0) // MS10
    _, out = run(models, stream(s, st, drop_axis=(k0 + 50, k0 + 55)))
    assert out[1]["jetson:status"] == "insufficient" and out[1]["jetson:alarm"] is False


def test_timeout_publishes_insufficient(models):
    s, st = make_series(n_cycles=3, seed=15)
    k0 = (st[1] - T0) // MS10
    _, out = run(models, stream(s, st, drop_axis=(k0 - 100, len(s.times_ns))))
    assert out[1]["jetson:status"] == "insufficient"
    assert "오지 않음" in out[1]["jetson:reason"]


def test_mid_process_start_skipped(models):
    s, st = make_series(n_cycles=2, seed=16)
    recs = stream(s, st)
    k_mid = st[0] + 100 * MS10
    _, out = run(models, [r for r in recs if r.epoch_ns >= k_mid])
    assert len(out) == 1 and out[0]["jetson:proc_start"].startswith(
        __import__("jetson_app.timeparse", fromlist=["x"]).format_epoch_ns(st[1])[:19])


def test_old_samples_pruned(models):
    s, st = make_series(n_cycles=6, seed=17)
    det, out = run(models, stream(s, st))
    assert len(out) == 6
    assert len(det.states[0].series.times_ns) < 600


def test_no_model_publishes_nothing():
    s, st = make_series(n_cycles=2, seed=18)
    _, out = run({}, stream(s, st))
    assert out == []
