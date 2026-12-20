# SynView implementation status

## Implemented

| Area | Behaviour | Verification |
|---|---|---|
| Native Rune shell | Overview, Datasets, Models, Experiments, Compare, Reports | Native headless rendering and Rust tests |
| Dataset registry | SQLite-backed roots and metadata; originals stay read-only | Rust tests |
| Dataset indexing | Background worker, per-image progress, cancellation flag, wake-driven UI polling | Rust cancellation test and native build |
| Dataset browser | 60 samples per page, image preview, dimensions, file size, annotation counts | Native screenshot with 9-scene fixture |
| Ground-truth overlays | Filled YOLO segmentation polygons and COCO compressed RLE masks | Native screenshot and RLE decoder test |
| Prediction overlays | Filled polygon and COCO RLE masks plus box outlines | Native screenshot with SegTest prediction JSON |
| SegTest artifacts | Mask shape, compressed COCO RLE and simplified polygons per detection | SegTest mask serialization test |
| Experiment progress | Per-image PROGRESS records, log monitor thread, Rune Waker and frame poll | Live SegTest inference run and native build |
| Experiment controls | Start, status, cancel, log tail | Native build and CLI run |
| Dataset comparison | Relative-path matching, SHA-256 image-content comparison and annotation-count differences | Existing implementation |
| Box evaluation | Class-aware matching, TP/FP/FN, precision, recall, F1, per-class and per-image summaries | Python tests |
| Segmentation evaluation | COCO polygon and compressed/uncompressed RLE decoding; mask IoU and mask metrics | Python tests |
| COCO AP | 101-point interpolated AP at IoU 0.50 through 0.95; mAP@[.50:.95] and per-threshold AP | Python tests |
| Reports | Persistent JSON evaluation reports in workspace and validation summaries | Python tests and generated report |

## Validation runs

### Deterministic mask/evaluator round-trip

`validation-data/syngen-gallery9/` contains nine 1280×720 synthetic RGB scenes copied from the existing SynGen `environment_gallery_9` output, with 36 target instance masks converted to COCO compressed RLE.

`validation-data/product-cutouts/` contains two real product cutout PNGs (orange and Coke bottle) with masks derived from their alpha channels. The public YOLOv8n-Seg COCO checkpoint was run on both images and evaluated against these masks.

`ground-truth-roundtrip.predictions.json` is a perfect-prediction fixture generated from the ground truth. It validates serialization and metric plumbing only; it is not a model benchmark. Expected result: 36 TP, 0 FP, 0 FN, box mAP@[.50:.95] = 1.0 and mean mask IoU = 1.0.

### Actual checkpoint inference

A public Ultralytics YOLOv8n-Seg COCO checkpoint was run through SegTest on all nine SynGen scenes on the aarch64 e-con CPU. The checkpoint loaded and all nine images completed. Median inference was about 462 ms/image; mean was about 513 ms/image. Detailed machine and run metadata are in `validation-data/model-inference-report.json`.

This is a real checkpoint inference smoke test, but not a valid target-class accuracy benchmark: the pretrained COCO model does not have the custom `iyzu_box` class used by the synthetic dataset. Its zero class matches are a taxonomy/domain mismatch, not a failed inference run. The actual predictions, annotated images, contact sheets and full logs remain under the ignored `validation-data/runs/` directory on e-con.

A small real product-cutout dataset was also built from two existing e-con product PNG assets (orange and Coke bottle); masks come from the source alpha channel. YOLOv8n-Seg completed both images. Evaluation: 1 TP, 2 FP, 1 FN, precision 0.333, recall 0.500, F1 0.400, mAP50 0.500, mAP@[.50:.95] 0.350, and matched mask IoU 0.881. The orange was detected; the bottle was missed. This validates real product-image inference and RLE evaluation, but the sample is only two isolated cutouts, not a camera-captured dataset. A camera-domain benchmark still requires a larger labeled capture set. A public COCO8-seg download attempt was blocked by a TLS reset from GitHub's release-assets host.

## Runtime notes

- Dataset indexing runs off the UI thread. Progress and cancellation are communicated through channels and a Rune Waker; the UI poll callback commits progress updates.
- SegTest prints a structured `PROGRESS` line for each image. SynView watches log growth and wakes the UI so progress is not dependent on manual refresh clicks.
- SegTest mask output contains compressed COCO RLE (lossless) plus simplified polygon contours (for fast preview). Evaluation prefers RLE when present.
- COCO mAP uses 101-point interpolation at ten IoU thresholds: 0.50, 0.55, …, 0.95. It is not a single-threshold AP alias.
- Matching is class-aware greedy one-to-one matching; COCO crowd-ignore semantics and area-range AP are not implemented.
- The preview can render COCO compressed RLE and polygon masks; class labels in the preview are not yet editable.

## Run and test

```bash
cd ~/local-code-twin/synview
./tools/run.sh
./tools/test.sh
```

SegTest model runtime used for the e-con smoke test:

```bash
cd ~/local-code-twin/seg-test
.venv/bin/python -m segtest.cli validate-config --config ../synview/validation-data/yolo-seg-validation.yaml
.venv/bin/python -m segtest.cli run --config ../synview/validation-data/yolo-seg-validation.yaml
```

## Screenshot review

`screenshots/` contains native Rune PNG captures. The dataset screen is captured with the nine-scene dataset and actual inference output so the filled ground-truth and prediction masks can be inspected together. Screenshots are native headless application frames, not desktop photographs.
