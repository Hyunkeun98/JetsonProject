import json

from jetson_app.config import ProcessSpec
from jetson_app.procdata import cycles_for, intervals_for, read_labels, read_messages, series_for

SPEC = ProcessSpec("proc4", "P:U4", "A:Pos", "A:Vel", "A:Trq", "공정4", 1.5, 1.1)


def ts(ms):
    s, r = divmod(ms, 1000)
    return f"2026-12-14T07:00:{s:02d}.{r:03d}000123+0000"


def write_run(d):
    d.mkdir()
    with open(d / "DX_AxisData.json", "w") as fh:
        for chunk in range(2):
            recs = [{"timestamp": ts(k * 10), "A:Pos": k, "A:Vel": 0.0, "A:Trq": 1.0, "X:Other": 9}
                    for k in range(chunk * 100, chunk * 100 + 100)]
            if chunk == 1:
                recs.append(recs[0])  # 중복 timestamp
            fh.write(json.dumps({"records": recs}) + "\n")
    with open(d / "DX_ProcStart.json", "w") as fh:
        states = [0] * 20 + [1] * 50 + [0] * 50 + [1] * 30   # 50 ms 간격
        for i in range(0, len(states), 5):
            fh.write(json.dumps({"records": [{"timestamp": ts(j * 50), "P:U4": states[j]}
                                             for j in range(i, i + 5)]}) + "\n")


def test_read_and_cycles(tmp_path):
    d = tmp_path / "run1"
    write_run(d)
    msgs = read_messages(d, ("P:U4", "A:Pos", "A:Vel", "A:Trq"))
    arrival = [max(r.epoch_ns for r in m) for m in msgs]
    assert arrival == sorted(arrival)
    recs = [r for m in msgs for r in m]
    assert all("X:Other" not in r.values for r in recs)
    s = series_for(recs, SPEC)
    assert len(s.times_ns) == 200 and s.pos[:3] == [0.0, 1.0, 2.0]
    iv = intervals_for(recs, "P:U4")
    assert len(iv) == 2 and iv[1][1] is None
    assert (iv[0][1] - iv[0][0]) == 2_500_000_000
    (c,) = cycles_for("run1", recs, SPEC)
    assert c.n == 1 and abs(c.duration_s - 2.5) < 1e-9


def test_load_run_cycles_matches_record_path(tmp_path):
    from jetson_app.procdata import load_run_cycles
    d = tmp_path / "run1"
    write_run(d)
    recs = [r for m in read_messages(d, ("P:U4", "A:Pos", "A:Vel", "A:Trq")) for r in m]
    (a,) = cycles_for("run1", recs, SPEC)
    (b,) = load_run_cycles("run1", d, [SPEC])["proc4"]
    assert (a.start_ns, a.duration_s, a.series) == (b.start_ns, b.duration_s, b.series)


def test_starts_mid_process_skipped():
    from jetson_app.mqtt_subscriber import Record
    recs = [Record("t", {"P:U4": v}, i) for i, v in enumerate([1, 1, 0, 0, 1, 0])]
    assert intervals_for(recs, "P:U4") == [(4, 5)]


def test_excluded_cycles():
    from jetson_app.procdata import excluded_cycles
    assert excluded_cycles({"학습 제외": "1, 10"}) == {1, 10}
    assert excluded_cycles({"학습제외": "3.0"}) == {3}
    assert excluded_cycles({"공정0": "정상"}) == set()
    import pytest
    with pytest.raises(ValueError):
        excluded_cycles({"학습 제외": "첫 사이클"})


def test_read_labels_csv(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(",공정0,공정4,비고\nrun7_1,정상,정상,\nrun9_zerror_2,정상,이상,메모\n,,,\n", encoding="utf-8")
    lab = read_labels(p)
    assert lab["run7_1"] == {"공정0": "정상", "공정4": "정상"}
    assert lab["run9_zerror_2"]["공정4"] == "이상"
