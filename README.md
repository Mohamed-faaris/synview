# SynView — Computer Vision Workspace

SynView is a standalone native Rust desktop application for dataset indexing, model inference, segmentation inspection, evaluation, comparison, and reporting. It does not import, launch, or require SegTest, and it can be checked out and run independently.

## Features

- Focused three-screen workflow: Evaluate, Datasets, and Results. Model registration, dataset selection, and batch evaluation are combined in the Evaluate workspace.
- Dataset import and persistent SQLite registry.
- Background, cancellable recursive indexing with live progress, image dimensions, file sizes, annotation counts, and manifest fingerprints.
- YOLO detection/segmentation labels and COCO instance annotations, including compressed and uncompressed RLE.
- Dataset browser with image preview and filled ground-truth/prediction mask overlays.
- SynView-owned YAML model configuration and inference runner.
- Ultralytics YOLO detection/segmentation inference adapter with a persistent model library and batch evaluation of all registered checkpoints.
- Content-addressed prediction cache: adding a new checkpoint evaluates only new/changed model inputs; unchanged model predictions are reused.
- Automatic model-to-model output agreement, including mean mask IoU, mask disagreement and unmatched instances, even when datasets are unlabelled.
- Automatic ground-truth evaluation for labelled datasets; unlabelled datasets never receive fabricated accuracy metrics.
- Per-image inference progress, run cancellation, prediction JSON, annotated images, and latency metrics.
- Dataset comparison using relative paths, SHA-256 image hashes, and annotation counts.
- Box and instance-mask evaluation: precision, recall, F1, per-class/per-image metrics, mask IoU, AP50, and COCO mAP@[.50:.95].
- Persistent evaluation reports in the SynView workspace.

## Intended user workflow

1. Open **Evaluate**.
2. Add a dataset folder once. SynView indexes it in the background and identifies labelled and unlabelled images.
3. Add each model checkpoint (`.pt`) once. Checkpoints are registered persistently.
4. Select the dataset and run **Run evaluation**. All registered models are included automatically.
5. Open **Results** for accuracy, mask quality, latency and model-to-model mask disagreement.

When a new checkpoint is added, unchanged model predictions are loaded from the cache. Only new or changed checkpoint/dataset/settings combinations require inference again. Ground-truth evaluation is recalculated against the current labels.

## Requirements

- Ubuntu/Linux, Rust toolchain, and Python 3.10+.
- Python evaluation dependencies are installed in SynView's own `.venv`.
- Model inference uses the optional Ultralytics backend. Install it only if inference is required.

## Setup

```bash
cd ~/local-code-twin/synview
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
# Optional: enable Ultralytics YOLO inference
.venv/bin/pip install -e '.[yolo]'
```

Build and run:

```bash
cargo check
cargo test
./tools/run.sh
```

Headless render:

```bash
cargo run -- --snap /tmp/synview.png
```

Run the standalone test suite:

```bash
./tools/test.sh
```

## Model configuration

Configs live in `configs/`. The starter library includes YOLOv8n-Seg and YOLOv8s-Seg examples; their `.pt` files are local-only under `validation-data/checkpoints/`. Existing configs are scanned at startup and valid checkpoint paths are added to the model library automatically. You can also import additional `.pt` checkpoints from the Evaluate screen.

```yaml
experiment:
  name: my-segmentation-run
  output_dir: ../workspace/runs

dataset:
  images: /absolute/path/to/images

inference:
  min_confidence: 0.25
  iou_threshold: 0.7
  image_size: 640

models:
  - name: model-a
    task: segment
    weights: /absolute/path/to/model.pt
    device: cpu
```

The main Evaluate screen lets you add a dataset folder and import `.pt` checkpoints once. SynView automatically detects YOLO/COCO annotations, runs every registered model against the selected dataset, computes ground-truth metrics when labels exist, and compares model outputs. A SHA-256 cache key over the checkpoint, image contents and inference settings reuses unchanged predictions. Use `--force` with the inference runner only when a deliberate recomputation is required. Outputs are written under `workspace/runs/<experiment>_<timestamp>/`.

The inference adapter currently supports Ultralytics YOLO checkpoints. Other model families need a native SynView adapter; they are not implicitly provided by another project.

## Prediction format

SynView writes `predictions.json` as a list of image records. Each record contains an absolute image path, model name, and detections. Each detection contains class ID/name, confidence, `bbox_xyxy`, and optional `mask_polygons` plus `mask_shape`. The evaluator also accepts compressed COCO RLE in prediction records supplied by external tools.

## Evaluation

For labelled datasets, evaluation runs automatically after inference. SynView supports YOLO labels and COCO instance JSON. It reports class-aware precision/recall/F1, box AP/mAP@[.50:.95], segmentation-mask AP/mAP@[.50:.95], mask IoU and mask F1 when segmentation geometry is available. For unlabelled datasets, SynView reports inference and mask statistics without claiming accuracy. When multiple models are evaluated, it also reports model-to-model mask agreement/disagreement and unmatched predictions. This output agreement is not ground-truth accuracy.

## Workspace and data safety

- `workspace/workspace.sqlite` stores dataset and model registry metadata.
- `workspace/logs/` stores experiment logs.
- `workspace/runs/` stores predictions, annotated images, and latency metrics.
- `workspace/reports/` stores evaluation reports.
- Original datasets and checkpoint files are read-only; SynView writes generated artifacts only under its workspace.
- Do not commit private datasets, checkpoints, or generated run outputs.

## Asset Library UI

The dataset workspace follows a visual local-asset-browser pattern: a searchable library, dataset sources, labelled/unlabelled filters, thumbnail cards, paging and a selected-asset inspector. It adapts the asset-discovery ideas of Polydex to segmentation datasets rather than copying its branding or commercial asset categories.

## Polydex-inspired Asset Library

The Datasets workspace is presented as a local Asset Library: searchable image cards, dataset source navigation, labelled/unlabelled filters, thumbnail previews, paging and a selected-asset inspector. Ground-truth and model prediction overlays remain visible in the inspector. The interaction pattern is adapted for segmentation review and does not reuse Poliigon's brand assets or commercial marketplace categories.
