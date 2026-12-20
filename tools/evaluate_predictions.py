"""Evaluate box and instance-mask predictions against YOLO or COCO ground truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def yolo_label_for(root: Path, image: Path) -> Path:
    rel = image.relative_to(root)
    parts = list(rel.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        rel = Path(*parts)
    else:
        rel = Path("labels") / rel
    return (root / rel).with_suffix(".txt")


def load_yolo_class_names(root: Path) -> dict[int, str]:
    candidates = [
        root / "data.yaml",
        root / "data.yml",
        *root.glob("*.yaml"),
        *root.glob("*.yml"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, list):
            return {index: str(name) for index, name in enumerate(names)}
        if isinstance(names, dict):
            return {int(index): str(name) for index, name in names.items()}
    return {}


def load_yolo(root: Path) -> dict[str, list[dict]]:
    class_names = load_yolo_class_names(root)
    ground_truth = {}
    for image in sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ):
        label = yolo_label_for(root, image)
        if not label.is_file():
            continue
        try:
            from PIL import Image

            width, height = Image.open(image).size
        except (OSError, ValueError):
            continue
        items = []
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 5:
                continue
            try:
                cls, cx, cy, w, h = int(float(fields[0])), *map(float, fields[1:5])
            except ValueError:
                continue
            polygon = None
            if len(fields) >= 7 and (len(fields) - 1) % 2 == 0:
                try:
                    coords = list(map(float, fields[1:]))
                    polygon = [[round(coords[i] * width), round(coords[i + 1] * height)]
                               for i in range(0, len(coords), 2)]
                except ValueError:
                    polygon = None
            if polygon:
                xs = [point[0] for point in polygon]
                ys = [point[1] for point in polygon]
                bbox = [min(xs), min(ys), max(xs), max(ys)]
            else:
                bbox = [(cx - w / 2) * width, (cy - h / 2) * height,
                        (cx + w / 2) * width, (cy + h / 2) * height]
            item = {"class_id": cls, "image_width": width, "image_height": height, "bbox": bbox}
            if cls in class_names:
                item["class_name"] = class_names[cls]
            if polygon:
                item["mask_polygons"] = [polygon]
            items.append(item)
        ground_truth[str(image.resolve())] = items
    return ground_truth


def load_coco(root: Path):
    candidates = [*root.glob("*.json"), *(root / "annotations").glob("*.json")]
    for candidate in candidates:
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not all(
            k in data for k in ("images", "annotations", "categories")
        ):
            continue
        categories = {
            int(category["id"]): str(category.get("name", category["id"]))
            for category in data["categories"]
        }
        images = {int(im["id"]): im for im in data["images"]}
        by_image = {str((root / image["file_name"]).resolve()): [] for image in images.values()}
        for ann in data["annotations"]:
            image = images.get(int(ann["image_id"]))
            if not image or "bbox" not in ann:
                continue
            bbox = ann["bbox"]
            class_id = int(ann["category_id"])
            by_image.setdefault(str((root / image["file_name"]).resolve()), []).append(
                {
                    "class_id": class_id,
                    "class_name": categories.get(class_id),
                    "image_width": int(image.get("width", 0)),
                    "image_height": int(image.get("height", 0)),
                    "bbox": [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]],
                    "mask_polygons": [
                        [[round(float(poly[i])), round(float(poly[i + 1]))]
                         for i in range(0, len(poly) - 1, 2)]
                        for poly in ann.get("segmentation", [])
                        if isinstance(poly, list) and len(poly) >= 6
                    ] if isinstance(ann.get("segmentation"), list) else [],
                    "mask_rle": ann.get("segmentation") if isinstance(ann.get("segmentation"), dict) else None,
                }
            )
        return by_image, candidate
    return None, None


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_matches(prediction: dict, target: dict) -> bool:
    pred_name = prediction.get("class_name")
    target_name = target.get("class_name")
    if pred_name and target_name:
        return str(pred_name).strip().casefold() == str(target_name).strip().casefold()
    return int(prediction.get("class_id", -1)) == int(target["class_id"])



def _class_label(item: dict) -> str:
    name = item.get("class_name")
    return str(name) if name else str(item.get("class_id", -1))


def average_precision_for_class(
    class_sample: dict, ground_truth: dict[str, list[dict]],
    predictions_by_path: dict[str, list[dict]], iou_threshold: float, use_masks: bool = False,
) -> dict:
    has_mask = lambda item: bool(item.get("mask_polygons") or item.get("mask_rle"))
    total_truth = sum(1 for items in ground_truth.values() for item in items
                      if class_matches(class_sample, item) and (not use_masks or has_mask(item)))
    candidates = []
    for image_path, predictions in predictions_by_path.items():
        for prediction in predictions:
            if class_matches(class_sample, prediction) and (not use_masks or has_mask(prediction)):
                candidates.append((float(prediction.get("confidence", 1.0)), image_path, prediction))
    candidates.sort(key=lambda row: row[0], reverse=True)
    matched: set[tuple[str, int]] = set()
    tp_flags, fp_flags = [], []
    for _, image_path, prediction in candidates:
        box = prediction.get("bbox_xyxy") or prediction.get("bbox")
        truth = ground_truth.get(image_path, [])
        best_index, best_iou = None, 0.0
        if box and len(box) == 4:
            for index, target in enumerate(truth):
                if not class_matches(class_sample, target) or (image_path, index) in matched:
                    continue
                overlap = polygon_mask_iou(prediction, target) if use_masks else box_iou(box, target["bbox"])
                if overlap is None:
                    continue
                if overlap > best_iou:
                    best_index, best_iou = index, overlap
        is_match = best_index is not None and best_iou >= iou_threshold
        if is_match:
            matched.add((image_path, best_index))
        tp_flags.append(1 if is_match else 0)
        fp_flags.append(0 if is_match else 1)
    cumulative_tp = cumulative_fp = 0
    recalls, precisions = [], []
    for tp_flag, fp_flag in zip(tp_flags, fp_flags):
        cumulative_tp += tp_flag; cumulative_fp += fp_flag
        recalls.append(cumulative_tp / total_truth if total_truth else 0.0)
        precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))
    ap = sum(max((p for r, p in zip(recalls, precisions) if r >= level), default=0.0)
             for level in (i / 100 for i in range(101))) / 101 if total_truth else None
    return {"ground_truth": total_truth, "predictions": len(candidates),
            "ap": round(ap, 6) if ap is not None else None}

def decode_instance_mask(item: dict, shape: tuple[int, int]):
    """Decode COCO RLE or polygon geometry to a binary mask."""
    import numpy as np
    from pycocotools import mask as mask_utils

    height, width = shape
    rle = item.get("mask_rle")
    if isinstance(rle, dict) and rle.get("counts") is not None:
        normalized = {"size": rle.get("size", [height, width]), "counts": rle["counts"]}
        if isinstance(normalized["counts"], str):
            normalized["counts"] = normalized["counts"].encode("ascii")
        if isinstance(normalized["counts"], list):
            normalized = mask_utils.frPyObjects(normalized, height, width)
        decoded = mask_utils.decode(normalized)
        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)
        return decoded.astype(bool)
    polygons = item.get("mask_polygons") or []
    valid = [[float(v) for point in poly for v in point] for poly in polygons if len(poly) >= 3]
    if not valid:
        return None
    rles = mask_utils.frPyObjects(valid, height, width)
    merged = mask_utils.merge(rles)
    return mask_utils.decode(merged).astype(bool)


def polygon_mask_iou(prediction: dict, target: dict) -> float | None:
    import numpy as np

    shape = prediction.get("mask_shape") or target.get("mask_shape") or [
        target.get("image_height", 0), target.get("image_width", 0)
    ]
    if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
        return None
    try:
        pred = decode_instance_mask(prediction, (int(shape[0]), int(shape[1])))
        truth = decode_instance_mask(target, (int(shape[0]), int(shape[1])))
    except (ImportError, ValueError, TypeError, KeyError):
        return None
    if pred is None or truth is None or pred.shape != truth.shape:
        return None
    union = int(np.logical_or(pred, truth).sum())
    return float(np.logical_and(pred, truth).sum() / union) if union else 0.0

def evaluate_model(
    model_name: str,
    ground_truth: dict[str, list[dict]],
    predictions_by_path: dict[str, list[dict]],
    iou_threshold: float,
    confidence_threshold: float,
) -> dict:
    tp = fp = fn = 0
    matched_ious = []
    per_image = []
    for image_path, truth in ground_truth.items():
        predictions = [
            prediction
            for prediction in predictions_by_path.get(image_path, [])
            if float(prediction.get("confidence", 1.0)) >= confidence_threshold
        ]
        candidates = []
        for prediction_index, prediction in enumerate(predictions):
            box = prediction.get("bbox_xyxy") or prediction.get("bbox")
            if not box or len(box) != 4:
                continue
            for truth_index, target in enumerate(truth):
                if not class_matches(prediction, target):
                    continue
                overlap = box_iou(box, target["bbox"])
                if overlap >= iou_threshold:
                    candidates.append((overlap, prediction_index, truth_index))
        candidates.sort(reverse=True)
        used_predictions, used_truth = set(), set()
        image_ious = []
        for overlap, prediction_index, truth_index in candidates:
            if (
                prediction_index not in used_predictions
                and truth_index not in used_truth
            ):
                used_predictions.add(prediction_index)
                used_truth.add(truth_index)
                matched_ious.append(overlap)
                image_ious.append(overlap)
        image_tp = len(used_predictions)
        image_fp = len(predictions) - image_tp
        image_fn = len(truth) - len(used_truth)
        tp += image_tp
        fp += image_fp
        fn += image_fn
        per_image.append(
            {
                "image": image_path,
                "tp": image_tp,
                "fp": image_fp,
                "fn": image_fn,
                "mean_matched_iou": sum(image_ious) / image_tp if image_tp else None,
            }
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    classes: list[dict] = []
    for items in ground_truth.values():
        for item in items:
            if not any(class_matches(existing, item) for existing in classes):
                classes.append(item)
    for items in predictions_by_path.values():
        for item in items:
            if not any(class_matches(existing, item) for existing in classes):
                classes.append(item)
    per_class = []
    for sample in sorted(classes, key=lambda item: _class_label(item).casefold()):
        class_tp = class_fp = class_fn = 0
        for image_path, items in ground_truth.items():
            preds = [p for p in predictions_by_path.get(image_path, [])
                     if class_matches(sample, p) and float(p.get("confidence", 1.0)) >= confidence_threshold]
            truths = [t for t in items if class_matches(sample, t)]
            pairs = []
            for pi, pred in enumerate(preds):
                box = pred.get("bbox_xyxy") or pred.get("bbox")
                if box and len(box) == 4:
                    for ti, target in enumerate(truths):
                        overlap = box_iou(box, target["bbox"])
                        if overlap >= iou_threshold:
                            pairs.append((overlap, pi, ti))
            used_p, used_t = set(), set()
            for _, pi, ti in sorted(pairs, reverse=True):
                if pi not in used_p and ti not in used_t:
                    used_p.add(pi); used_t.add(ti)
            class_tp += len(used_p); class_fp += len(preds) - len(used_p); class_fn += len(truths) - len(used_t)
        class_precision = class_tp / (class_tp + class_fp) if class_tp + class_fp else 0.0
        class_recall = class_tp / (class_tp + class_fn) if class_tp + class_fn else 0.0
        class_f1 = 2 * class_precision * class_recall / (class_precision + class_recall) if class_precision + class_recall else 0.0
        ap_result = average_precision_for_class(sample, ground_truth, predictions_by_path, iou_threshold)
        per_class.append({"class": _class_label(sample), "tp": class_tp, "fp": class_fp, "fn": class_fn,
                          "precision": round(class_precision, 6), "recall": round(class_recall, 6),
                          "f1": round(class_f1, 6), **ap_result})
    thresholds = [round(0.50 + 0.05 * index, 2) for index in range(10)]
    ap_by_iou = {}
    for threshold in thresholds:
        class_aps = []
        for class_sample in classes:
            ap_value = average_precision_for_class(class_sample, ground_truth, predictions_by_path, threshold)["ap"]
            if ap_value is not None:
                class_aps.append(ap_value)
        ap_by_iou[f"{threshold:.2f}"] = round(sum(class_aps) / len(class_aps), 6) if class_aps else None
    valid_aps = [value for value in ap_by_iou.values() if value is not None]
    has_segmentation = any(item.get("mask_polygons") or item.get("mask_rle")
                           for items in ground_truth.values() for item in items)
    mask_ap_by_iou = {}
    if has_segmentation:
        for threshold in thresholds:
            class_aps = []
            for class_sample in classes:
                ap_value = average_precision_for_class(
                    class_sample, ground_truth, predictions_by_path, threshold, use_masks=True
                )["ap"]
                if ap_value is not None:
                    class_aps.append(ap_value)
            mask_ap_by_iou[f"{threshold:.2f}"] = round(sum(class_aps) / len(class_aps), 6) if class_aps else None
    valid_mask_aps = [value for value in mask_ap_by_iou.values() if value is not None]
    mask_tp = mask_fp = mask_fn = 0
    mask_ious = []
    mask_images = 0
    for image_path, truth_items in ground_truth.items():
        truth_masks = [item for item in truth_items if item.get("mask_polygons") or item.get("mask_rle")]
        pred_masks = [item for item in predictions_by_path.get(image_path, [])
                      if (item.get("mask_polygons") or item.get("mask_rle"))
                      and float(item.get("confidence", 1.0)) >= confidence_threshold]
        if not truth_masks and not pred_masks:
            continue
        mask_images += 1
        pairs = []
        for pi, pred in enumerate(pred_masks):
            for ti, target in enumerate(truth_masks):
                if class_matches(pred, target):
                    overlap = polygon_mask_iou(pred, target)
                    if overlap is not None and overlap >= iou_threshold:
                        pairs.append((overlap, pi, ti))
        used_p, used_t = set(), set()
        for overlap, pi, ti in sorted(pairs, reverse=True):
            if pi not in used_p and ti not in used_t:
                used_p.add(pi); used_t.add(ti); mask_ious.append(overlap)
        mask_tp += len(used_p)
        mask_fp += len(pred_masks) - len(used_p)
        mask_fn += len(truth_masks) - len(used_t)
    mask_precision = mask_tp / (mask_tp + mask_fp) if mask_tp + mask_fp else 0.0
    mask_recall = mask_tp / (mask_tp + mask_fn) if mask_tp + mask_fn else 0.0
    mask_f1 = 2 * mask_precision * mask_recall / (mask_precision + mask_recall) if mask_precision + mask_recall else 0.0
    return {
        "model": model_name,
        "images_with_ground_truth": len(ground_truth),
        "images_with_predictions": len(predictions_by_path),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6),
        "mean_matched_box_iou": round(sum(matched_ious) / len(matched_ious), 6) if matched_ious else None,
        "map50": ap_by_iou.get("0.50"),
        "map50_95": round(sum(valid_aps) / len(valid_aps), 6) if valid_aps else None,
        "ap_by_iou": ap_by_iou,
        "mask_map50": mask_ap_by_iou.get("0.50"),
        "mask_map50_95": round(sum(valid_mask_aps) / len(valid_mask_aps), 6) if valid_mask_aps else None,
        "mask_ap_by_iou": mask_ap_by_iou,
        "ap_definition": "101-point interpolated AP; COCO mAP averages class AP over IoU 0.50:0.95 in 0.05 steps",
        "mask_metrics": {"images_with_masks": mask_images, "tp": mask_tp, "fp": mask_fp, "fn": mask_fn,
                         "precision": round(mask_precision, 6), "recall": round(mask_recall, 6),
                         "f1": round(mask_f1, 6),
                         "mean_matched_mask_iou": round(sum(mask_ious) / len(mask_ious), 6) if mask_ious else None},
        "per_class": per_class, "per_image": per_image,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.dataset.expanduser().resolve()
    predictions_path = args.predictions.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {root}")
    if not predictions_path.is_file():
        raise SystemExit(f"Predictions file does not exist: {predictions_path}")

    ground_truth, coco_file = load_coco(root)
    annotation_format = "COCO" if ground_truth is not None else "YOLO detection"
    if ground_truth is None:
        ground_truth = load_yolo(root)
    if not ground_truth:
        raise SystemExit(
            "No supported ground-truth annotations found. Expected COCO instances JSON or YOLO labels/*.txt."
        )

    records = json.loads(predictions_path.read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = records.get("predictions", records.get("images", []))
    predictions_by_model: dict[str, dict[str, list[dict]]] = {}
    for record in records:
        image = record.get("image") or record.get("image_path")
        if not image:
            continue
        try:
            image_key = str(Path(image).expanduser().resolve())
        except (OSError, RuntimeError):
            image_key = str(image)
        model_name = str(record.get("model") or "default")
        image_predictions = predictions_by_model.setdefault(model_name, {}).setdefault(image_key, [])
        image_predictions.extend(record.get("detections", []))

    model_results = [
        evaluate_model(
            model_name,
            ground_truth,
            predictions,
            args.iou_threshold,
            args.confidence_threshold,
        )
        for model_name, predictions in sorted(predictions_by_model.items())
    ]
    result = {
        "annotation_format": annotation_format,
        "annotation_file": str(coco_file) if coco_file else None,
        "predictions_file": str(predictions_path),
        "iou_threshold": args.iou_threshold,
        "confidence_threshold": args.confidence_threshold,
        "class_matching": "case-insensitive class names when both sides provide them; numeric class IDs otherwise",
        "models": model_results,
        "limitations": [
            "Mask metrics require pycocotools and segmentation geometry in both ground truth and predictions.",
            "Class-aware greedy one-to-one matching at the configured IoU threshold.",
            "Box AP and segmentation-mask AP use 101-point interpolation and average ten IoU thresholds from .50 to .95.",
        ],
    }
    if len(model_results) == 1:
        result.update(model_results[0])
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
