import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).parents[1] / "tools" / "evaluate_predictions.py"


def test_yolo_ground_truth_evaluation(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    image = tmp_path / "images" / "sample.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    (tmp_path / "labels" / "sample.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "image": str(image.resolve()),
                    "detections": [
                        {
                            "class_id": 0,
                            "confidence": 0.95,
                            "bbox_xyxy": [30, 30, 70, 70],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(tmp_path),
            "--predictions",
            str(predictions),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(result.stdout)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["f1"] == 1.0
    assert metrics["map50"] == 1.0
    assert metrics["map50_95"] == 1.0
    assert metrics["per_class"][0]["ap"] == 1.0


def test_coco_ground_truth_evaluation(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    image = tmp_path / "images" / "sample.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    coco = {
        "images": [
            {"id": 1, "file_name": "images/sample.png", "width": 100, "height": 100}
        ],
        "categories": [{"id": 3, "name": "object"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 3, "bbox": [30, 30, 40, 40]}
        ],
    }
    (tmp_path / "annotations" / "instances.json").write_text(
        json.dumps(coco), encoding="utf-8"
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "image": str(image.resolve()),
                    "detections": [
                        {
                            "class_id": 3,
                            "confidence": 0.95,
                            "bbox_xyxy": [30, 30, 70, 70],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(tmp_path),
            "--predictions",
            str(predictions),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(result.stdout)
    assert metrics["annotation_format"] == "COCO"
    assert metrics["tp"] == 1
    assert metrics["f1"] == 1.0


def test_multiple_model_predictions_are_evaluated_separately(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    image = tmp_path / "images" / "sample.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    (tmp_path / "labels" / "sample.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "image": str(image.resolve()),
                    "model": "good-model",
                    "detections": [
                        {
                            "class_id": 0,
                            "confidence": 0.95,
                            "bbox_xyxy": [30, 30, 70, 70],
                        }
                    ],
                },
                {
                    "image": str(image.resolve()),
                    "model": "bad-model",
                    "detections": [
                        {"class_id": 0, "confidence": 0.95, "bbox_xyxy": [0, 0, 10, 10]}
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            str(tmp_path),
            "--predictions",
            str(predictions),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(result.stdout)
    by_model = {entry["model"]: entry for entry in metrics["models"]}
    assert by_model["good-model"]["tp"] == 1
    assert by_model["bad-model"]["fp"] == 1
    assert by_model["bad-model"]["fn"] == 1


def test_polygon_mask_evaluation_and_map_metrics(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    image = tmp_path / "images" / "mask.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    (tmp_path / "labels" / "mask.txt").write_text(
        "0 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n", encoding="utf-8"
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps([{
        "image": str(image.resolve()),
        "model": "seg-model",
        "detections": [{
            "class_id": 0,
            "class_name": "object",
            "confidence": 0.99,
            "bbox_xyxy": [30, 30, 70, 70],
            "mask_shape": [100, 100],
            "mask_polygons": [[[30, 30], [70, 30], [70, 70], [30, 70]]],
        }],
    }]), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--dataset", str(tmp_path), "--predictions", str(predictions)],
        check=True, capture_output=True, text=True,
    )
    metrics = json.loads(result.stdout)
    assert metrics["map50"] == 1.0
    assert metrics["mask_metrics"]["tp"] == 1
    assert metrics["mask_metrics"]["mean_matched_mask_iou"] == 1.0
    assert metrics["mask_map50"] == 1.0
    assert metrics["mask_map50_95"] == 1.0


def test_coco_rle_and_map_50_95(tmp_path: Path) -> None:
    import numpy as np
    from pycocotools import mask as mask_utils

    (tmp_path / "images").mkdir()
    (tmp_path / "annotations").mkdir()
    image = tmp_path / "images" / "rle.png"
    Image.new("RGB", (32, 32), (30, 40, 50)).save(image)
    mask = np.zeros((32, 32), dtype=np.uint8, order="F")
    mask[8:24, 8:24] = 1
    rle = mask_utils.encode(mask)
    rle["counts"] = rle["counts"].decode("ascii")
    coco = {
        "images": [{"id": 1, "file_name": "images/rle.png", "width": 32, "height": 32}],
        "categories": [{"id": 4, "name": "box"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 4,
                         "bbox": [8, 8, 16, 16], "segmentation": rle}],
    }
    (tmp_path / "annotations" / "instances.json").write_text(json.dumps(coco), encoding="utf-8")
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps([{
        "image": str(image.resolve()), "model": "rle-model", "detections": [{
            "class_id": 4, "class_name": "box", "confidence": 0.99,
            "bbox_xyxy": [8, 8, 24, 24], "mask_shape": [32, 32], "mask_rle": rle,
        }],
    }]), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), "--dataset", str(tmp_path),
                             "--predictions", str(predictions)], check=True, capture_output=True, text=True)
    metrics = json.loads(result.stdout)
    assert metrics["map50_95"] == 1.0
    assert metrics["ap_by_iou"]["0.95"] == 1.0
    assert metrics["models"][0]["mask_metrics"]["mean_matched_mask_iou"] == 1.0
    assert metrics["models"][0]["mask_map50_95"] == 1.0


def test_multiple_records_for_same_model_and_image_are_merged(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir(); (tmp_path / "labels").mkdir()
    image = tmp_path / "images" / "multi.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    (tmp_path / "labels" / "multi.txt").write_text(
        "0 0.25 0.25 0.2 0.2\n0 0.75 0.75 0.2 0.2\n", encoding="utf-8"
    )
    predictions = tmp_path / "predictions.json"
    records = []
    for box in ([15, 15, 35, 35], [65, 65, 85, 85]):
        records.append({"image": str(image.resolve()), "model": "split-records",
                        "detections": [{"class_id": 0, "confidence": 0.9, "bbox_xyxy": box}]})
    predictions.write_text(json.dumps(records), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), "--dataset", str(tmp_path),
                             "--predictions", str(predictions)], check=True, capture_output=True, text=True)
    metrics = json.loads(result.stdout)
    assert metrics["tp"] == 2 and metrics["fp"] == 0 and metrics["fn"] == 0
    assert metrics["map50_95"] == 1.0
