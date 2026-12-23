import json

import yaml

from jetson_app.config import load_equipment_config
from jetson_app.procdata import load_run_cycles, read_labels
from jetson_app.procmodel import load_models, model_path
from jetson_app.procmodel_cli import judge, main

from test_procmodel import MS10, T0, make_series


def ts(ns):
    from datetime import datetime, timezone
    s, r = divmod(ns, 1_000_000_000)
    return datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{r:09d}+0000"


def write_run(d, series, starts):
    d.mkdir()
    on = set()
    for s0 in starts:
        k0 = (s0 - T0) // MS10
        on.update(range(k0, k0 + 200))
    n = len(series.times_ns)
    with open(d / "DX_AxisData.json", "w") as fh:
        for c0 in range(0, n, 100):
            fh.write(json.dumps({"records": [
                {"timestamp": ts(series.times_ns[k]), "A:Pos": series.pos[k], "A:Vel": series.vel[k],
                 "A:Trq": series.trq[k]} for k in range(c0, min(n, c0 + 100))]}) + "\n")
    with open(d / "DX_ProcStart.json", "w") as fh:
        for c0 in range(0, n, 5):
            fh.write(json.dumps({"records": [{"timestamp": ts(series.times_ns[k]), "S:on": int(k in on)}
                                             for k in range(c0, min(n, c0 + 5))]}) + "\n")


def make_data(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    for i, run in enumerate(["n1", "n2", "n3"]):
        write_run(root / run, *make_series(n_cycles=8, seed=100 + i))
    write_run(root / "bad", *make_series(n_cycles=3, seed=200, trq_offset={0: 3.0, 1: 3.0, 2: 3.0}))
    (tmp_path / "labels.csv").write_text(",공정A\nn1,정상\nn2,정상\nn3,정상\nbad,이상\n", encoding="utf-8")
    cfg = {
        "equipment_id": "eq", "resample_interval_ms": 100, "window_size": 30,
        "mqtt": {"subscribe_topics": ["dx1/x"], "publish_topic": "o", "command_topic": "c"},
        "groups": {"g": {"tags": ["A:Pos", "A:Vel", "A:Trq"]}},
        "calibration": {"max_duration": "1d", "min_samples": 10},
        "process_detector": {"publish_topic": "jetson/eq/process", "processes": [
            {"name": "pa", "state_tag": "S:on", "pos_tag": "A:Pos", "vel_tag": "A:Vel", "trq_tag": "A:Trq",
             "label_column": "공정A", "margin_summary": 1.5, "margin_spike": 1.5}]},
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return root


def test_train_validate_replay(tmp_path, capsys):
    root = make_data(tmp_path)
    common = ["--config", str(tmp_path / "c.yaml"), "--labels", str(tmp_path / "labels.csv"),
              "--data-root", str(root)]
    assert main(["train", *common, "--model-dir", str(tmp_path / "m")]) == 0
    m = load_models(model_path(tmp_path / "m", "eq"))["pa"]
    assert m.n_cycles == 24 and m.train_runs == ["n1", "n2", "n3"]

    assert main(["validate", *common]) == 0
    out = capsys.readouterr().out
    assert "오탐 0/24" in out and "검출 3/3" in out

    assert main(["replay", "--config", str(tmp_path / "c.yaml"), "--model-dir", str(tmp_path / "m"),
                 "--run-dir", str(root / "bad")]) == 0
    out = capsys.readouterr().out
    assert "판정 3건, 알람 3건" in out


def test_replay_matches_offline(tmp_path):
    root = make_data(tmp_path)
    main(["train", "--config", str(tmp_path / "c.yaml"), "--labels", str(tmp_path / "labels.csv"),
          "--data-root", str(root), "--model-dir", str(tmp_path / "m")])
    cfg = load_equipment_config(tmp_path / "c.yaml")
    spec = cfg.process_detector.processes[0]
    m = load_models(model_path(tmp_path / "m", "eq"))["pa"]
    offline = [round(judge(m, spec, c)[1], 3) for c in load_run_cycles("bad", root / "bad", [spec])["pa"]]

    from jetson_app.process_detector import ProcessDetector
    from jetson_app.procdata import read_messages
    det = ProcessDetector(cfg.process_detector, {"pa": m})
    online = [rec["jetson:summary_ratio"] for msg in read_messages(root / "bad", cfg.process_detector.tags)
              for r in msg for rec in det.add(r)]
    assert online == offline and len(online) == 3
