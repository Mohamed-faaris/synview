#!/usr/bin/env python3
"""Run Ultralytics models and write SynView's standalone prediction format."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inference_cache_key(weights: Path, images: list[Path], model_spec: dict, inference: dict, visualization: dict) -> str:
    digest = hashlib.sha256()
    digest.update(sha256_file(weights).encode())
    digest.update(json.dumps({"task": model_spec.get("task"), "device": model_spec.get("device", "cpu"),
                              "inference": inference, "visualization": visualization}, sort_keys=True).encode())
    for image in images:
        digest.update(str(image).encode())
        digest.update(sha256_file(image).encode())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", choices=("run", "compare"), default="run")
    parser.add_argument("--force", action="store_true", help="Ignore cached predictions and recompute all selected models")
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base = config_path.parent
    experiment = config.get("experiment", {})
    dataset = config.get("dataset", {})
    inference = config.get("inference", {})
    visualization = config.get("visualization", {})
    image_root = resolve(base, dataset["images"])
    if not image_root.is_dir():
        raise SystemExit(f"Image directory does not exist: {image_root}")
    images = sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"No supported images found in {image_root}")
    models = config.get("models", [])
    if not models:
        raise SystemExit("Config must contain at least one model in 'models'")
    if args.mode == "run" and len(models) > 1:
        models = models[:1]
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics is not installed. Activate SynView's .venv and run: pip install -e '.[yolo]'") from exc

    output_root = resolve(base, experiment.get("output_dir", "workspace/runs"))
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"{experiment.get('name', 'synview-experiment')}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict] = []
    model_metrics = []
    total = len(images) * len(models)
    completed = 0
    for model_spec in models:
        model_name = str(model_spec.get("name") or Path(model_spec["weights"]).stem)
        weights = resolve(base, model_spec["weights"])
        if not weights.is_file():
            raise SystemExit(f"Checkpoint does not exist for {model_name}: {weights}")
        cache_key = inference_cache_key(weights, images, model_spec, inference, visualization)
        cache_file = cache_dir / f"{cache_key}.json"
        if cache_file.is_file() and not args.force:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_records = cached.get("predictions", [])
            for record in cached_records:
                record["model"] = model_name
            predictions.extend(cached_records)
            cached_metrics = dict(cached.get("metrics", {}))
            cached_metrics["model"] = model_name
            cached_metrics["cached"] = True
            model_metrics.append(cached_metrics)
            completed += len(images)
            print(f"CACHE model={model_name} status=hit images={len(images)}", flush=True)
            for index, _ in enumerate(images, start=1):
                print(f"PROGRESS model={model_name} image={completed-len(images)+index}/{total} success={index} failed=0 cache=hit", flush=True)
            continue
        model = YOLO(str(weights), task=model_spec.get("task") or None)
        names = model.names
        model_start = time.perf_counter()
        durations = []
        for image_path in images:
            started = time.perf_counter()
            result = model.predict(
                source=str(image_path),
                conf=float(inference.get("min_confidence", inference.get("confidence_threshold", 0.25))),
                iou=float(inference.get("iou_threshold", 0.7)),
                imgsz=int(inference.get("image_size", 640)),
                device=model_spec.get("device", "cpu"),
                verbose=False,
            )[0]
            elapsed_ms = (time.perf_counter() - started) * 1000
            durations.append(elapsed_ms)
            detections = []
            boxes = result.boxes
            masks = result.masks
            if boxes is not None:
                xyxy = boxes.xyxy.cpu().tolist()
                classes = boxes.cls.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                polygons = masks.xy if masks is not None else []
                for index, (box, class_id, confidence) in enumerate(zip(xyxy, classes, confidences)):
                    polygon = polygons[index].tolist() if index < len(polygons) else None
                    detection = {
                        "class_id": int(class_id),
                        "class_name": str(names.get(int(class_id), int(class_id))) if isinstance(names, dict) else str(names[int(class_id)]),
                        "confidence": float(confidence),
                        "bbox_xyxy": [float(v) for v in box],
                    }
                    if polygon:
                        detection["mask_polygons"] = [[[float(x), float(y)] for x, y in polygon]]
                        detection["mask_shape"] = [int(result.orig_shape[0]), int(result.orig_shape[1])]
                    detections.append(detection)
            predictions.append({"image": str(image_path.resolve()), "model": model_name, "detections": detections})
            if visualization.get("save_annotated_images", True):
                annotated = result.plot(
                    masks=bool(visualization.get("draw_masks", True)),
                    boxes=bool(visualization.get("draw_boxes", True)),
                    labels=True,
                    conf=bool(visualization.get("show_confidence", True)),
                )
                import cv2
                annotated_dir = run_dir / "annotated" / model_name
                annotated_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(annotated_dir / f"{image_path.stem}.jpg"), annotated)
            completed += 1
            print(
                f"PROGRESS model={model_name} image={completed}/{total} success={completed} failed=0 detections={len(detections)} inference_ms={elapsed_ms:.1f}",
                flush=True,
            )
        model_metric = {
            "model": model_name,
            "images": len(images),
            "total_inference_ms": round(sum(durations), 3),
            "mean_inference_ms": round(sum(durations) / len(durations), 3),
            "median_inference_ms": round(sorted(durations)[len(durations) // 2], 3),
            "wall_time_ms": round((time.perf_counter() - model_start) * 1000, 3),
            "cached": False,
        }
        model_metrics.append(model_metric)
        model_records = [record for record in predictions if record.get("model") == model_name]
        cache_file.write_text(json.dumps({"predictions": model_records, "metrics": model_metric}, indent=2), encoding="utf-8")
        del model
    predictions_path = run_dir / "predictions.json"
    metrics_path = run_dir / "metrics.json"
    predictions_path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps({"models": model_metrics, "images": len(images)}, indent=2), encoding="utf-8")
    print(f"OUTPUT predictions={predictions_path}", flush=True)
    print(f"OUTPUT metrics={metrics_path}", flush=True)

    # Automatically evaluate when annotations exist. Unlabelled datasets still
    # receive inference and mask statistics, but never fabricated accuracy scores.
    evaluator = Path(__file__).with_name("evaluate_predictions.py")
    evaluation_path = run_dir / "evaluation.json"
    evaluation = subprocess.run(
        [sys.executable, str(evaluator), "--dataset", str(image_root),
         "--predictions", str(predictions_path), "--output", str(evaluation_path)],
        capture_output=True, text=True, check=False,
    )
    if evaluation.returncode == 0:
        summary = json.loads(evaluation.stdout)
        for item in summary.get("models", []):
            mask = item.get("mask_metrics", {})
            print(f"EVALUATION model={item['model']} mAP50={item.get('map50')} "
                  f"mAP50_95={item.get('map50_95')} mask_IoU={mask.get('mean_matched_mask_iou')} "
                  f"mask_F1={mask.get('f1')}", flush=True)
        print(f"OUTPUT evaluation={evaluation_path}", flush=True)
    else:
        reason = evaluation.stderr.strip().splitlines()[-1] if evaluation.stderr.strip() else "No compatible annotations"
        print(f"GROUND_TRUTH status=unavailable reason={reason}", flush=True)

    if len(model_metrics) > 1:
        comparison_path = run_dir / "model-comparison.json"
        comparison_script = Path(__file__).with_name("compare_predictions.py")
        comparison = subprocess.run(
            [sys.executable, str(comparison_script), "--predictions", str(predictions_path),
             "--output", str(comparison_path)], capture_output=True, text=True, check=False,
        )
        if comparison.returncode == 0:
            summary = json.loads(comparison.stdout)
            for pair in summary.get("pairs", []):
                print(f"AGREEMENT models={pair['model_a']}|{pair['model_b']} "
                      f"mask_IoU={pair.get('mean_mask_iou')} "
                      f"mask_disagreement={pair.get('mask_disagreement')} "
                      f"unmatched={pair['unmatched_a']}|{pair['unmatched_b']}", flush=True)
            print(f"OUTPUT model_comparison={comparison_path}", flush=True)
        else:
            print(f"AGREEMENT status=failed reason={comparison.stderr.strip()}", flush=True)


if __name__ == "__main__":
    main()
