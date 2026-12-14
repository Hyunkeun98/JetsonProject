"""길이 설정을 초로 적는 키(window_seconds 등): 읽을 때 resample_interval_ms로 스텝 수로 바뀐다."""
from pathlib import Path

import pytest

from jetson_app.config import ConfigError, load_equipment_config, seconds_to_steps

HEAD = """\
equipment_id: "t"
mqtt:
  subscribe_topics: ["dx1/A"]
  publish_topic: "jetson/t/anomaly"
  command_topic: "jetson/t/cmd"
tags: ["a:b"]
"""


def _load(tmp_path, body: str):
    path = tmp_path / "c.yaml"
    path.write_text(HEAD + body, encoding="utf-8")
    return load_equipment_config(path)


SECONDS_BODY = """\
window_seconds: 3
alarm: {confirm_seconds: 0.3}
calibration: {max_duration: 7d, min_seconds: 300}
training: {max_seconds: 2000}
"""


def test_seconds_keys_at_100ms_match_old_step_values(tmp_path):
    c = _load(tmp_path, "resample_interval_ms: 100\n" + SECONDS_BODY)
    assert c.window_size == 30
    assert c.alarm.confirm_steps == 3
    assert c.calibration.min_samples == 3000
    assert c.training.max_samples == 20000


def test_same_seconds_at_10ms_give_ten_times_the_steps(tmp_path):
    c = _load(tmp_path, "resample_interval_ms: 10\n" + SECONDS_BODY)
    assert (c.window_size, c.alarm.confirm_steps, c.calibration.min_samples, c.training.max_samples) == (
        300, 30, 30000, 200000,
    )


def test_deviation_confirm_seconds(tmp_path):
    c = _load(
        tmp_path,
        "resample_interval_ms: 10\nwindow_seconds: 3\ncalibration: {max_duration: 7d, min_samples: 10}\n"
        "deviation: {signals: {x: \"a:c\"}, confirm_seconds: 0.05}\n",
    )
    assert c.deviation.confirm_steps == 5


BASE = "resample_interval_ms: 100\n"
PAIRS = [
    ("window_size: 30\nwindow_seconds: 3\ncalibration: {max_duration: 7d, min_samples: 10}\n", "window"),
    ("window_size: 30\nalarm: {confirm_steps: 3, confirm_seconds: 0.3}\ncalibration: {max_duration: 7d, min_samples: 10}\n", "confirm"),
    ("window_size: 30\ncalibration: {max_duration: 7d, min_samples: 10}\n"
     "deviation: {signals: {x: \"a:c\"}, confirm_steps: 1, confirm_seconds: 0.1}\n", "confirm"),
    ("window_size: 30\ncalibration: {max_duration: 7d, min_samples: 10, min_seconds: 1}\n", "min_s"),
    ("window_size: 30\ncalibration: {max_duration: 7d, min_samples: 10}\ntraining: {max_samples: 5, max_seconds: 1}\n", "max_s"),
]


@pytest.mark.parametrize("body,word", PAIRS)
def test_both_keys_is_an_error(tmp_path, body, word):
    with pytest.raises(ConfigError, match=word):
        _load(tmp_path, BASE + body)


def test_missing_window_names_both_keys(tmp_path):
    with pytest.raises(ConfigError) as e:
        _load(tmp_path, BASE + "calibration: {max_duration: 7d, min_samples: 10}\n")
    assert "window_size" in str(e.value) and "window_seconds" in str(e.value)


def test_missing_min_samples_names_both_keys(tmp_path):
    with pytest.raises(ConfigError) as e:
        _load(tmp_path, BASE + "window_size: 30\ncalibration: {max_duration: 7d}\n")
    assert "min_samples" in str(e.value) and "min_seconds" in str(e.value)


@pytest.mark.parametrize("bad", ["0", "-1", '"3"', "true"])
def test_bad_seconds_values(tmp_path, bad):
    with pytest.raises(ConfigError, match="window_seconds"):
        _load(tmp_path, BASE + f"window_seconds: {bad}\ncalibration: {{max_duration: 7d, min_samples: 10}}\n")


def test_seconds_shorter_than_interval_is_one_step(tmp_path):
    c = _load(tmp_path, BASE + "window_seconds: 0.001\ncalibration: {max_duration: 7d, min_samples: 10}\n")
    assert c.window_size == 1


def test_bad_interval_is_reported_before_seconds_are_converted(tmp_path):
    with pytest.raises(ConfigError, match="resample_interval_ms"):
        _load(tmp_path, "resample_interval_ms: 0\nwindow_seconds: 3\ncalibration: {max_duration: 7d, min_samples: 10}\n")


def test_seconds_to_steps():
    assert seconds_to_steps(3, 100) == 30
    assert seconds_to_steps(3, 10) == 300
    assert seconds_to_steps(0.001, 100) == 1


def test_old_step_keys_unchanged():
    c = load_equipment_config(Path(__file__).resolve().parents[1] / "configs" / "nx5.yaml")
    assert (c.window_size, c.alarm.confirm_steps, c.calibration.min_samples) == (30, 3, 3000)
    assert c.training.max_samples == 20000
