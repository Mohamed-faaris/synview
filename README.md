# SynView — SegTest Studio

SynView is a native Rust desktop workspace built with [Rune](https://github.com/anomalyco/rune) for browsing computer-vision datasets and reviewing SegTest model results.

## Current implementation

- Rune native app shell with Overview, Datasets, Models, Experiments, Compare, and Reports pages.
- Folder-based dataset import through the native folder picker.
- Persistent dataset registry in `workspace/workspace.sqlite`.
- Background/cancellable recursive image indexing with live progress, dimensions, file sizes, sample ordering, and a dataset manifest fingerprint.
- YOLO label discovery and COCO instance annotation count discovery.
- Dataset browser with dataset list, sample list, selected-image preview, and annotation/sample metadata.
- SegTest YAML config discovery and file picker.
- Single-model inference and multi-model comparison launch through the existing SegTest CLI, with latest prediction artifact discovery.
- Background SegTest comparison process launch with log capture and manual status refresh.
- Dataset-vs-dataset relative-path comparison.
- Model-vs-dataset box and instance-mask evaluation for YOLO and COCO ground truth, including compressed RLE.
- Filled ground-truth and model mask overlays in the dataset image inspector.
- Per-image experiment progress streamed through the native UI using Rune's wake/poll lifecycle.
- COCO mAP@[0.50:0.95] and per-threshold AP reports.
- Model-vs-model comparison through the existing SegTest `compare` command.
- Reports page that discovers SegTest HTML/JSON/CSV artifacts.

The first implementation is intentionally incremental. See [implementation status](docs/implementation-status.md) for supported formats and current limitations.

## Workspace layout

This checkout is intended to live at `~/local-code-twin/synview`, beside the existing SegTest checkout at `~/local-code-twin/seg-test`.

```text
local-code-twin/
  synview/
    Cargo.toml
    src/main.rs
    tools/evaluate_predictions.py
    workspace/                 # local runtime data; ignored by Git
  seg-test/
    src/segtest/               # existing Python inference adapters
    configs/
    runs/                      # generated experiment artifacts
```

## Build and run

The current Rune revision is pinned in `Cargo.toml`:

`07912dbb8259af5fcda0f6350afdd9f670b7bb39`

Build:

```bash
cd ~/local-code-twin/synview
cargo check
cargo test
./tools/run.sh
```

Headless render (useful on the e-con machine when no desktop display is attached):

```bash
cargo run -- --snap /tmp/synview.png
```

Rune is pre-release, so update the pinned revision only as a deliberate dependency upgrade. The official Rune README documents the native UI and headless render workflow: https://github.com/anomalyco/rune

## SegTest setup

Install the lightweight SegTest runtime and development dependencies. This does not install YOLO or RF-DETR model runtimes:

```bash
cd ~/local-code-twin/seg-test
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

Install the model backend you need separately, following the SegTest README:

```bash
.venv/bin/pip install -e '.[yolo]'
# or
.venv/bin/pip install -e '.[rfdetr]'
```

SynView invokes the existing SegTest Python package. It does not reimplement YOLO, RF-DETR, or custom model loading.

## Comparison semantics

- **Dataset vs Dataset:** currently compares relative sample paths and reports added/removed paths. Content-hash and annotation-geometry diffs remain planned.
- **Model vs Dataset:** evaluates class-aware one-to-one box and mask matches. Reports precision, recall, F1, per-class/per-image results, mask IoU, AP50 and COCO mAP@[0.50:0.95].
- **Model vs Model:** delegates inference and report generation to SegTest's existing compare workflow.

Ground-truth metrics are only meaningful when annotations and model class names are compatible. SegTest stores lossless compressed COCO RLE plus simplified preview polygons. The validation data includes synthetic SynGen scenes, real e-con product cutout images with alpha-derived masks, and a public YOLOv8n-Seg checkpoint inference run. See `validation-data/README.md` for sample sizes and accuracy limitations.

## Data safety

- Original image and annotation files are read-only from SynView.
- Dataset metadata is stored in `workspace/workspace.sqlite`.
- SegTest predictions and reports remain in the SegTest run directory.
- Local database, logs, and generated outputs are excluded from Git.
- Do not commit model weights, private datasets, or generated run artifacts.
