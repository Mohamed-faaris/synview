import importlib.util
import json
import sys
import types
from pathlib import Path

import yaml
from PIL import Image

SCRIPT = Path(__file__).parents[1] / "tools" / "run_inference.py"


class Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class FakeResult:
    orig_shape = (48, 64)
    masks = None

    class Boxes:
        xyxy = Tensor([[10.0, 8.0, 40.0, 36.0]])
        cls = Tensor([0.0])
        conf = Tensor([0.9])

    boxes = Boxes()


class FakeYOLO:
    def __init__(self, weights, task=None):
        assert Path(weights).is_file()
        self.names = {0: "object"}

    def predict(self, **kwargs):
        return [FakeResult()]


def test_standalone_inference_runner_writes_synview_predictions(tmp_path, monkeypatch, capsys):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = image_dir / "sample.png"
    Image.new("RGB", (64, 48), "white").save(image)
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fake checkpoint")
    config = {
        "experiment": {"name": "test-run", "output_dir": "runs"},
        "dataset": {"images": "images"},
        "inference": {"min_confidence": 0.2, "image_size": 64},
        "visualization": {"save_annotated_images": False},
        "models": [{"name": "fake", "task": "detect", "weights": "model.pt", "device": "cpu"}],
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--config", str(config_path)])
    spec = importlib.util.spec_from_file_location("synview_run_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    module.main()

    output = capsys.readouterr().out
    assert "PROGRESS model=fake image=1/1" in output
    assert "GROUND_TRUTH status=unavailable" in output
    run_dir = next(path for path in (tmp_path / "runs").iterdir() if path.is_dir() and path.name != ".cache")
    predictions = json.loads((run_dir / "predictions.json").read_text(encoding="utf-8"))
    assert predictions[0]["image"] == str(image.resolve())
    assert predictions[0]["detections"][0]["class_name"] == "object"
    assert predictions[0]["detections"][0]["bbox_xyxy"] == [10.0, 8.0, 40.0, 36.0]
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["models"][0]["images"] == 1


def test_existing_model_predictions_are_reused_on_next_comparison(tmp_path, monkeypatch, capsys):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (64, 48), "white").save(image_dir / "sample.png")
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fake checkpoint")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "experiment": {"name": "cache-test", "output_dir": "runs"},
        "dataset": {"images": "images"},
        "visualization": {"save_annotated_images": False},
        "models": [{"name": "cached-model", "weights": "model.pt", "device": "cpu"}],
    }), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--config", str(config_path), "--mode", "compare"])
    spec = importlib.util.spec_from_file_location("synview_cache_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    module.main()
    capsys.readouterr()

    class MustNotLoadModel:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Existing model should be served from cache")

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=MustNotLoadModel))
    module.main()
    output = capsys.readouterr().out
    assert "CACHE model=cached-model status=hit images=1" in output
    run_dirs = sorted((tmp_path / "runs").glob("cache-test_*"))
    latest = json.loads((run_dirs[-1] / "metrics.json").read_text(encoding="utf-8"))
    assert latest["models"][0]["cached"] is True
