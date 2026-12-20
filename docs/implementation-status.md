# SynView implementation status

## Implemented

| Area | Behaviour | Verification |
|---|---|---|
| Native Rune shell | Overview, Datasets, Models, Experiments, Compare, Reports | Native headless rendering and Rust tests |
| Dataset registry | SQLite-backed roots and metadata; originals stay read-only | Rust tests |
| Dataset indexing | Background worker, per-image progress, cancellation flag, wake-driven UI polling | Rust cancellation test and native build |
| Dataset browser | 60 samples per page, image preview, dimensions, file size, annotation counts | Native screenshot with nine-scene fixture |
| Ground-truth overlays | Filled YOLO segmentation polygons and COCO compressed RLE masks | Native screenshot and RLE decoder test |
| Prediction overlays | Filled polygon and COCO RLE masks plus box outlines | Native screenshot and prediction JSON fixture |
| Inference | SynView-owned Python runner and Ultralytics YOLO adapter | Runner CLI and checkpoint smoke test |
| Experiment progress | Per-image PROGRESS records, log monitor thread, Rune Waker and frame poll | Native inference run and native build |
| Experiment controls | Start, status, cancel, log tail | Native build and runner CLI |
| Dataset comparison | Relative-path matching, SHA-256 image-content comparison and annotation-count differences | Rust implementation |
| Box evaluation | Class-aware matching, TP/FP/FN, precision, recall, F1, per-class and per-image summaries | Python tests |
| Segmentation evaluation | COCO polygon and compressed/uncompressed RLE decoding; mask IoU and mask metrics | Python tests |
| COCO AP | 101-point interpolated box AP and mask AP at IoU 0.50 through 0.95; box/mask mAP@[.50:.95] and per-threshold AP | Python tests |
| Reports | Persistent JSON evaluation reports in SynView workspace | Python tests and generated report |

## Standalone architecture

SynView does not depend on a sibling checkout, package import, CLI, virtual environment, or output directory from SegTest. Python dependencies are declared in this repository's `pyproject.toml` and installed into `synview/.venv`. Model inference is invoked through `tools/run_inference.py`; prediction/evaluation formats are owned by SynView. The current inference adapter supports Ultralytics YOLO detection and segmentation models. Additional model families require their own SynView adapter implementation.

## Validation data

`validation-data/syngen-gallery9/` contains nine 1280×720 synthetic RGB scenes with 36 instance masks converted to COCO compressed RLE. `validation-data/product-cutouts/` contains two real product cutout PNGs with masks derived from their alpha channels. Public YOLOv8n-Seg and YOLOv8s-Seg checkpoints are retained locally as validation evidence; generated outputs and model weights are not required for a normal SynView installation.

A deterministic perfect-prediction fixture validates serialization and metric plumbing only; it is not a model benchmark. Two distinct official checkpoints were run on the same two product cutouts. Ground-truth mask IoU was 0.873 for YOLOv8n-Seg and 0.904 for YOLOv8s-Seg; their model-to-model mean mask IoU was 0.848 (15.2% disagreement), with unmatched detections 2/3. This remains a two-image smoke benchmark, not representative camera-captured production accuracy. The pretrained COCO models also do not include the custom `iyzu_box` synthetic-scene class, so zero class matches on those scenes are a taxonomy mismatch rather than an inference failure.

## Runtime notes and limitations

- Dataset indexing runs off the UI thread. Progress and cancellation are communicated through channels and a Rune Waker; the UI poll callback commits progress updates.
- The SynView inference runner emits a structured `PROGRESS` line per image. SynView watches log growth and wakes the UI.
- Predictions include class ID/name, confidence, XYXY boxes, and polygon masks. The evaluator accepts compressed COCO RLE when present.
- Box AP and segmentation-mask AP use 101-point interpolation at ten IoU thresholds: 0.50, 0.55, …, 0.95.
- Matching is class-aware greedy one-to-one matching; COCO crowd-ignore semantics and area-range AP are not implemented.
- The preview can render COCO compressed RLE and polygon masks; class labels in the preview are not yet editable.
- Current native model inference adapter is Ultralytics YOLO. Other model frameworks are not yet supported.

## Run and test

```bash
cd ~/local-code-twin/synview
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pip install -e '.[yolo]'  # only when running YOLO inference
./tools/test.sh
./tools/run.sh
```

## Asset Library design update

The Dataset page has been redesigned as a visual Asset Library inspired by Polydex's local library workflow: searchable asset cards, source-library navigation, annotation-state filters, paging, thumbnail previews and a selected-asset inspector. SynView's library categories remain dataset-centric (labelled/unlabelled and source dataset) so the interface maps to segmentation review rather than 3D marketplace asset types.

## Polydex-inspired Asset Library UI

The former text-heavy dataset list has been redesigned as a visual local asset browser. It includes dataset sources, filename search, labelled/unlabelled filters, thumbnail cards, pagination and a persistent image inspector with ground-truth/prediction overlays. The design takes inspiration from Polydex's searchable local asset library and intelligent visual browsing while keeping SynView's segmentation-specific workflow and branding.


## User workflow redesign (2026-12-21)

The navigation is reduced to three user-facing destinations: **Evaluate**, **Datasets**, and **Results**. Model registry, experiment controls, and comparison configuration are no longer separate top-level tabs. The Evaluate screen combines dataset selection, checkpoint registration, dataset label coverage, and one batch-evaluation action.

- Model checkpoints are registered once in the SQLite model library; compatible existing YAML configs are imported automatically. The current importer accepts Ultralytics `.pt` checkpoints.
- The Evaluate action runs every registered model against the selected dataset.
- Inference caching uses checkpoint SHA-256, image paths/content hashes, task/device and inference settings. A cache hit reuses the old predictions and latency record; only new or changed model inputs run inference again. Ground-truth evaluation is still recalculated against current annotations.
- Empty YOLO label files are treated as labelled negative images, not unlabelled samples. COCO images with no object annotations remain part of the labelled split.
- After inference, labelled datasets automatically produce ground-truth evaluation JSON. Unlabelled datasets retain prediction/latency outputs but do not produce accuracy metrics.
- When two or more models are evaluated, `model-comparison.json` reports per-pair mean mask IoU, mask disagreement, unmatched detections and per-image counts even when no ground truth exists. This is output agreement, not accuracy.
- Ground-truth results now include both box mAP and segmentation-mask mAP across IoU .50–.95; mask IoU/F1 remain separate operating-threshold diagnostics.
- Results displays ground-truth mAP/mask IoU separately from model-to-model mask agreement and inference latency.

Validation: nine Rust tests and nine Python tests pass; Ruff passes. A real YOLOv8n-Seg run on the two product cutouts was followed by a second run that reused cached predictions. A two-model comparison using distinct YOLOv8n-Seg and YOLOv8s-Seg checkpoints verified model-agreement output (mean mask IoU 0.847544, disagreement 0.152456, unmatched detections 2/3). A separate same-checkpoint cache test also confirmed exact prediction reuse.
