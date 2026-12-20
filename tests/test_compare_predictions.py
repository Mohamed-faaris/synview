import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "tools" / "compare_predictions.py"


def test_model_output_comparison_reports_mask_disagreement_without_ground_truth(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(b"placeholder")
    polygon_a = [[10, 10], [40, 10], [40, 40], [10, 40]]
    polygon_b = [[15, 10], [45, 10], [45, 40], [15, 40]]
    records = [
        {"image": str(image), "model": "baseline", "detections": [
            {"class_id": 0, "class_name": "object", "confidence": 0.9,
             "bbox_xyxy": [10, 10, 40, 40], "mask_shape": [64, 64], "mask_polygons": [polygon_a]}]},
        {"image": str(image), "model": "candidate", "detections": [
            {"class_id": 0, "class_name": "object", "confidence": 0.8,
             "bbox_xyxy": [15, 10, 45, 40], "mask_shape": [64, 64], "mask_polygons": [polygon_b]}]},
    ]
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps(records), encoding="utf-8")
    result = subprocess.run([sys.executable, str(SCRIPT), "--predictions", str(predictions)],
                            check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    pair = report["pairs"][0]
    assert report["accuracy_available"] is False
    assert pair["matched_instances"] == 1
    assert pair["mean_mask_iou"] is not None
    assert 0 < pair["mask_disagreement"] < 1
    assert "not accuracy" in pair["interpretation"].lower()
