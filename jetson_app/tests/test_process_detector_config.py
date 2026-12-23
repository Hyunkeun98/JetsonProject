import pytest
import yaml

from jetson_app.config import ConfigError, load_equipment_config

BASE = {
    "equipment_id": "nx5",
    "mqtt": {"subscribe_topics": ["dx1/AxisData", "dx1/ProcStart"], "publish_topic": "jetson/nx5/anomaly",
             "command_topic": "jetson/nx5/cmd"},
    "groups": {"axis_z": {"state_tag": "P:U4", "tags": ["A:ZPos", "A:ZVel", "A:ZTrq"]}},
    "resample_interval_ms": 100,
    "window_size": 30,
    "calibration": {"max_duration": "7d", "min_samples": 10},
}

PROC = {
    "publish_topic": "jetson/nx5/process",
    "processes": [
        {"name": "proc4", "state_tag": "P:U4", "pos_tag": "A:ZPos", "vel_tag": "A:ZVel", "trq_tag": "A:ZTrq",
         "label_column": "공정4", "margin_summary": 1.5, "margin_spike": 1.1},
    ],
}


def _write(tmp_path, data):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_parses_process_detector(tmp_path):
    cfg = load_equipment_config(_write(tmp_path, {**BASE, "process_detector": PROC}))
    pd = cfg.process_detector
    assert pd.publish_topic == "jetson/nx5/process"
    assert pd.pad_s == 0.5 and pd.align_s == 0.3 and pd.wait_timeout_s == 5.0
    (spec,) = pd.processes
    assert spec.name == "proc4" and spec.label_column == "공정4"
    assert spec.axis_tags == ("A:ZPos", "A:ZVel", "A:ZTrq")
    assert (spec.margin_summary, spec.margin_spike) == (1.5, 1.1)


def test_absent_is_none(tmp_path):
    assert load_equipment_config(_write(tmp_path, BASE)).process_detector is None


def test_detector_tags_added_to_all_tags(tmp_path):
    proc = {**PROC, "processes": [{**PROC["processes"][0], "trq_tag": "A:Other"}]}
    cfg = load_equipment_config(_write(tmp_path, {**BASE, "process_detector": proc}))
    assert "A:Other" in cfg.all_tags
    assert cfg.all_tags.count("A:ZPos") == 1


@pytest.mark.parametrize("bad", [
    {"processes": PROC["processes"] * 2},
    {"processes": [{**PROC["processes"][0], "margin_spike": 0}]},
    {"processes": [{**PROC["processes"][0], "pos_tag": ""}]},
    {"processes": []},
    {"publish_topic": "dx1/AxisData"},
    {"unknown": 1},
])
def test_invalid(tmp_path, bad):
    with pytest.raises(ConfigError):
        load_equipment_config(_write(tmp_path, {**BASE, "process_detector": {**PROC, **bad}}))
