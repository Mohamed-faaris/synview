"""Compare model outputs on identical images, including mask disagreement without labels."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from evaluate_predictions import box_iou, class_matches, polygon_mask_iou


def load_predictions(path: Path) -> dict[str, dict[str, list[dict]]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = records.get("predictions", records.get("images", []))
    grouped: dict[str, dict[str, list[dict]]] = {}
    for record in records:
        image = record.get("image") or record.get("image_path")
        if not image:
            continue
        model = str(record.get("model") or "default")
        grouped.setdefault(model, {}).setdefault(str(Path(image).expanduser().resolve()), []).extend(
            record.get("detections", [])
        )
    return grouped


def compare_pair(name_a: str, name_b: str, left: dict, right: dict, threshold: float) -> dict:
    images = sorted(set(left) | set(right))
    total_a = total_b = matched = 0
    mask_ious: list[float] = []
    box_ious: list[float] = []
    confidence_deltas: list[float] = []
    per_image = []
    for image in images:
        a = left.get(image, [])
        b = right.get(image, [])
        total_a += len(a)
        total_b += len(b)
        pairs = []
        for index_a, det_a in enumerate(a):
            for index_b, det_b in enumerate(b):
                if not class_matches(det_a, det_b):
                    continue
                mask_iou = polygon_mask_iou(det_a, det_b)
                box_a = det_a.get("bbox_xyxy") or det_a.get("bbox")
                box_b = det_b.get("bbox_xyxy") or det_b.get("bbox")
                overlap = mask_iou if mask_iou is not None else (box_iou(box_a, box_b) if box_a and box_b else 0.0)
                if overlap >= threshold:
                    pairs.append((overlap, index_a, index_b, mask_iou))
        used_a: set[int] = set()
        used_b: set[int] = set()
        image_mask_ious = []
        image_box_ious = []
        for overlap, index_a, index_b, mask_iou in sorted(pairs, reverse=True):
            if index_a in used_a or index_b in used_b:
                continue
            used_a.add(index_a)
            used_b.add(index_b)
            matched += 1
            box_a = a[index_a].get("bbox_xyxy") or a[index_a].get("bbox")
            box_b = b[index_b].get("bbox_xyxy") or b[index_b].get("bbox")
            if box_a and box_b:
                box_value = box_iou(box_a, box_b)
                box_ious.append(box_value)
                image_box_ious.append(box_value)
            if mask_iou is not None:
                mask_ious.append(mask_iou)
                image_mask_ious.append(mask_iou)
            confidence_deltas.append(abs(float(a[index_a].get("confidence", 0.0)) - float(b[index_b].get("confidence", 0.0))))
        per_image.append({
            "image": image,
            "detections_a": len(a),
            "detections_b": len(b),
            "matched": len(used_a),
            "unmatched_a": len(a) - len(used_a),
            "unmatched_b": len(b) - len(used_b),
            "mean_mask_iou": round(sum(image_mask_ious) / len(image_mask_ious), 6) if image_mask_ious else None,
        })
    return {
        "model_a": name_a,
        "model_b": name_b,
        "images": len(images),
        "detections_a": total_a,
        "detections_b": total_b,
        "matched_instances": matched,
        "unmatched_a": total_a - matched,
        "unmatched_b": total_b - matched,
        "mean_mask_iou": round(sum(mask_ious) / len(mask_ious), 6) if mask_ious else None,
        "mask_disagreement": round(1.0 - sum(mask_ious) / len(mask_ious), 6) if mask_ious else None,
        "mean_box_iou": round(sum(box_ious) / len(box_ious), 6) if box_ious else None,
        "mean_confidence_delta": round(sum(confidence_deltas) / len(confidence_deltas), 6) if confidence_deltas else None,
        "per_image": per_image,
        "interpretation": "Output agreement only. This is not accuracy; ground-truth annotations are required for accuracy metrics.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    grouped = load_predictions(args.predictions)
    results = [compare_pair(a, b, grouped[a], grouped[b], args.iou_threshold)
               for a, b in itertools.combinations(sorted(grouped), 2)]
    result = {"comparison_type": "model_output_agreement", "iou_threshold": args.iou_threshold,
              "accuracy_available": False, "pairs": results}
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
