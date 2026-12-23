import random

import pytest

from jetson_app.procmodel import (
    AxisSeries, Cycle, cut_raw, load_models, save_models, score, train_process,
)

T0 = 1_700_000_000_000_000_000
MS10 = 10_000_000


def make_series(n_cycles=20, seed=0, trq_offset=None, spike=None, shift=None, cv0=None):
    """사이클마다 2 s 공정: 0.3~1.3 s에 사다리꼴 이동(Pos 0→100), 공정 사이 3 s 정지."""
    rnd = random.Random(seed)
    t, pos, vel, trq, starts = [], [], [], [], []
    period = 500  # 5 s
    for c in range(n_cycles):
        base = 100 + c * period
        sh = (shift or {}).get(c, 0)
        starts.append(T0 + (base) * MS10)
        for k in range(period):
            i = k - 100 - sh        # 공정 시작 기준 샘플 번호
            if 30 <= i < 130:
                u = (i - 30) / 100
                p, v = 100 * u, 100.0
                q = 5.0
            elif i >= 130:
                p, v, q = 100.0, 0.0, 1.0
            else:
                p, v, q = 0.0, 0.0, 1.0
            if trq_offset and c in trq_offset and 30 <= i < 130:
                q += trq_offset[c]
            if spike and c in spike and i in (60, 61):
                q += spike[c]
            if cv0 and c in cv0:
                p -= 280
            t.append(T0 + (c * period + k) * MS10)
            pos.append(p + rnd.gauss(0, 0.001))
            vel.append(v + rnd.gauss(0, 0.2))
            trq.append(q + rnd.gauss(0, 0.2))
    return AxisSeries(t, pos, vel, trq), starts


def cycles(series, starts, run="r"):
    return [Cycle(run, i + 1, s, 2.0, series) for i, s in enumerate(starts)]


def ratio(m, c):
    s = score(m, cut_raw(c.series, c.start_ns, m.pad + m.align, m.raw_length), c.duration_s)
    return s.summary / m.thr_summary, s.spike / m.thr_spike, s


@pytest.fixture(scope="module")
def model():
    s, st = make_series()
    return train_process("p", cycles(s, st), 0.5, 0.3)


def test_shapes(model):
    assert model.length == 300 and model.pad == 50 and model.align == 30
    assert model.n_cycles == 20 and model.excluded == []
    assert model.thr_summary > 0 and model.thr_spike > 0


def test_normal_unseen_cycle_below_threshold(model):
    s, st = make_series(n_cycles=3, seed=7)
    for c in cycles(s, st):
        a, b, _ = ratio(model, c)
        assert a < 1.5 and b < 1.5


def test_torque_level_shift_detected(model):
    s, st = make_series(n_cycles=1, seed=8, trq_offset={0: 3.0})
    a, _, sc = ratio(model, cycles(s, st)[0])
    assert a > 1.5 and sc.top_feature in ("trq_mean", "trq_moving", "trq_max")


def test_short_spike_detected(model):
    s, st = make_series(n_cycles=1, seed=9, spike={0: 6.0})
    _, b, sc = ratio(model, cycles(s, st)[0])
    assert b > 1.5 and abs(sc.top_time_s - 0.6) < 0.05


def test_shifted_cycle_aligned(model):
    s, st = make_series(n_cycles=1, seed=10, shift={0: 10})
    a, b, _ = ratio(model, cycles(s, st)[0])
    assert a < 1.5 and b < 1.5


def test_extreme_cycle_excluded():
    s, st = make_series(n_cycles=12, seed=3, cv0={0})
    m = train_process("p", cycles(s, st), 0.5, 0.3)
    assert m.n_cycles == 11 and m.excluded and m.excluded[0].startswith("r#1")


def test_gap_returns_none():
    s, st = make_series(n_cycles=2)
    del s.times_ns[150:155], s.pos[150:155], s.vel[150:155], s.trq[150:155]
    assert cut_raw(s, st[0], 80, 360) is None


def test_save_load_roundtrip(model, tmp_path):
    p = tmp_path / "m.procmodel.json"
    save_models(p, {"p": model})
    assert load_models(p)["p"] == model
