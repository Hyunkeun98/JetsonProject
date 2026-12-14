"""tools/data_recorder.py 의 화면 밖 부분(파일 쓰기, 사이클·공정 계산, 유실 표시)."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import data_recorder as dr  # noqa: E402

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 11, 19, 14, 3, 21, 512000, tzinfo=KST)


def proc(**on):
    values = {f"NX5_ProcStart:U{n}_ProcStart": 0 for n in range(11)}
    for name, v in on.items():
        values[f"NX5_ProcStart:{name}_ProcStart"] = v
    return json.dumps({"records": [dict(timestamp="2026-11-19T05:00:00.0+0000", **values)]}).encode()


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def make(tmp_path, folder="run6_normal_1", clock=None):
    return dr.Session(tmp_path, folder, clock=clock or Clock(), now=lambda: NOW)


def test_payloads_go_to_one_file_per_topic_one_line_each(tmp_path):
    s = make(tmp_path)
    s.write("dx1/AxisData", b'{"records":[1]}')
    s.write("dx1/AxisData", b'{"records":[2]}')
    s.write("dx1/SenData", b'{"records":[3]}')
    s.close()
    d = tmp_path / "run6_normal_1"
    assert (d / "DX_AxisData.json").read_text(encoding="utf-8") == '{"records":[1]}\n{"records":[2]}\n'
    assert (d / "DX_SenData.json").read_text(encoding="utf-8") == '{"records":[3]}\n'


def test_refuses_a_folder_that_already_has_data(tmp_path):
    d = tmp_path / "run6_normal_1"
    d.mkdir()
    (d / "DX_AxisData.json").write_text("x", encoding="utf-8")
    with pytest.raises(dr.RecorderError):
        make(tmp_path)
    assert (d / "DX_AxisData.json").read_text(encoding="utf-8") == "x"


def test_an_existing_empty_folder_is_fine(tmp_path):
    (tmp_path / "run6_normal_1").mkdir()
    make(tmp_path).close()


@pytest.mark.parametrize("name", ["", "   ", "a/b", "a\\b", "..", "a:b", "a*b"])
def test_refuses_bad_folder_names(tmp_path, name):
    with pytest.raises(dr.RecorderError):
        make(tmp_path, folder=name)


def test_labels_record_pc_time_cycle_process_and_text(tmp_path):
    s = make(tmp_path)
    s.write("dx1/ProcStart", proc(U0=1))
    s.write("dx1/ProcStart", proc(U0=0))
    s.write("dx1/ProcStart", proc(U4=1))
    line = s.label("Z축 이상 워크")
    s.close()
    # PC 시각 + 그때 받은 마지막 데이터의 DX1 시각(시계가 달라도 데이터와 맞출 수 있게)
    assert line == "2026-11-19T14:03:21.512+09:00\tDX1 2026-11-19T05:00:00.0+0000\t사이클 1\t공정 4\tZ축 이상 워크"
    lines = (tmp_path / "run6_normal_1" / "labels.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "2026-11-19T14:03:21.512+09:00\tDX1 -\t시작"
    assert lines[1] == line
    assert lines[2] == "2026-11-19T14:03:21.512+09:00\tDX1 2026-11-19T05:00:00.0+0000\t정지 (메시지 3개)"


def test_cycle_counts_rising_edges_of_process_0_only(tmp_path):
    s = make(tmp_path)
    assert (s.tracker.cycle, s.tracker.process) == (0, None)
    s.write("dx1/ProcStart", proc(U0=1))
    s.write("dx1/ProcStart", proc(U0=1))          # 계속 켜져 있음: 새 사이클 아님
    assert s.tracker.cycle == 1
    s.write("dx1/ProcStart", proc(U0=0, U10=1))
    assert (s.tracker.cycle, s.tracker.process) == (1, 10)
    s.write("dx1/ProcStart", proc(U0=1))
    assert (s.tracker.cycle, s.tracker.process) == (2, 0)
    s.close()


def test_label_before_any_cycle_and_empty_text(tmp_path):
    s = make(tmp_path)
    assert s.label("  ") is None
    assert s.label("x") == "2026-11-19T14:03:21.512+09:00\tDX1 -\t사이클 0\t공정 -\tx"
    s.close()


def test_rates_and_silent_topics(tmp_path):
    clock = Clock()
    s = make(tmp_path, clock=clock)
    for _ in range(50):
        s.write("dx1/AxisData", b"{}")
        clock.t += 0.1
    st = s.stats()
    assert st["rates"]["dx1/AxisData"] == pytest.approx(10.0, rel=0.1)
    assert st["silent"] == []                     # 아직 10초가 안 됨
    clock.t += 6
    assert set(s.stats()["silent"]) == {"dx1/ProcStart", "dx1/SenData", "dx1/TaktTime"}  # 시작 후 10초 넘게 안 옴
    clock.t += 5
    assert "dx1/AxisData" in s.stats()["silent"]
    s.close()


def test_settings_round_trip_and_defaults(tmp_path):
    path = tmp_path / "settings.json"
    assert dr.load_settings(path) == {"host": dr.DEFAULT_HOST, "port": dr.DEFAULT_PORT, "folder": ""}
    dr.save_settings(path, {"host": "192.168.250.202", "port": 1884, "folder": "run6_normal_2"})
    assert dr.load_settings(path) == {"host": "192.168.250.202", "port": 1884, "folder": "run6_normal_2"}
    path.write_text("broken", encoding="utf-8")
    assert dr.load_settings(path)["host"] == dr.DEFAULT_HOST
