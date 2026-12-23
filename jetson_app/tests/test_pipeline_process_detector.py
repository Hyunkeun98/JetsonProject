import json
import time

from jetson_app.config import load_equipment_config
from jetson_app.pipeline import build_pipeline
from jetson_app.procmodel import load_models, model_path

from test_procmodel import make_series
from test_procmodel_cli import make_data
from test_process_detector import stream


class FakeClient:
    def __init__(self):
        self.sent = []

    def publish(self, topic, payload):
        self.sent.append((topic, json.loads(payload)))

        class R:
            rc = 0
        return R()


def test_pipeline_publishes_process_results(tmp_path):
    from jetson_app.procmodel_cli import main
    root = make_data(tmp_path)
    main(["train", "--config", str(tmp_path / "c.yaml"), "--labels", str(tmp_path / "labels.csv"),
          "--data-root", str(root), "--model-dir", str(tmp_path / "m")])
    config = load_equipment_config(tmp_path / "c.yaml")
    pipe = build_pipeline(config=config, calibration_dir=tmp_path / "cal", model_dir=tmp_path / "m",
                          train_fn=lambda s: None)
    assert pipe.process_worker is not None
    fake = FakeClient()
    pipe.process_worker._publish = lambda rec: fake.publish("jetson/eq/process", json.dumps({"records": [rec]}))
    s, st = make_series(n_cycles=2, seed=300, trq_offset={1: 3.0})
    on_record = pipe.mqtt_subscriber._on_record
    for r in stream(s, st):
        on_record(r)
    deadline = time.time() + 10
    while len(fake.sent) < 2 and time.time() < deadline:
        time.sleep(0.05)
    pipe.process_worker.stop()
    alarms = [m["records"][0]["jetson:alarm"] for _, m in fake.sent]
    assert alarms == [False, True]


def test_pipeline_without_model_file_does_not_publish(tmp_path, capsys):
    make_data(tmp_path)
    config = load_equipment_config(tmp_path / "c.yaml")
    pipe = build_pipeline(config=config, calibration_dir=tmp_path / "cal", model_dir=tmp_path / "none",
                          train_fn=lambda s: None)
    assert "공정 정상 기준 파일이 없어" in capsys.readouterr().out
    pipe.process_worker.stop()
