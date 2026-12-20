# Dataset and evaluation workflows

This document defines the behaviour of the dataset workspace and the three comparison modes.

## 1. Dataset lifecycle

```text
Import source
  -> detect layout and annotation format
  -> index images and metadata
  -> validate references and geometry
  -> normalize annotations
  -> create immutable dataset version
  -> browse / inspect / create subsets
  -> attach dataset version to experiments and comparisons
```

Import must be non-destructive. A dataset can reference files in place or copy them into managed storage. The UI must show which mode is active and warn if a referenced source becomes unavailable.

### Supported initial formats

| Format | Images | Boxes | Masks / polygons | Notes |
|---|---:|---:|---:|---|
| COCO instances | Yes | Yes | Yes | Read categories, images, annotations, segmentation |
| YOLO detection | Yes | Yes | No | Resolve class names from data.yaml when available |
| YOLO segmentation | Yes | Yes | Yes | Preserve normalized polygon coordinates |
| Image folder / manifest | Yes | No | No | Valid for inference-only and unlabelled browsing |

Do not silently guess class names or annotation formats. Show detection confidence and allow the user to correct the format before import.

## 2. Dataset browser

### Dataset overview
Show:
- Total images and total labelled images
- Unlabelled images
- Annotation and instance counts
- Class distribution
- Split distribution
- Image dimensions and formats
- Invalid/missing files
- Duplicate content hashes
- Import source and dataset version

### Image grid
Each tile should show a thumbnail, filename, dimensions, annotation count, split, and validation state. Optional overlay preview should be switchable so dense masks do not obscure image browsing.

Controls:
- Grid/list toggle
- Search
- Sort and filters
- Multi-select
- Create subset from selection
- Open inspector
- Compare selected samples or datasets

The grid must be virtualized. Thumbnails must be generated asynchronously and cached by content hash plus rendering options.

### Annotation inspector
The inspector must render the original image and annotations as independent layers. Users can toggle boxes, masks, polygons, labels, and instance IDs. Selecting an annotation highlights the matching geometry and opens its metadata.

## 3. Model vs Dataset

### Preconditions
- The experiment references an immutable dataset version.
- Prediction sample IDs map to dataset sample IDs.
- Annotation format is supported and class mappings are explicit.
- Task types are compatible (detection with detection; instance segmentation with compatible masks).

If any precondition fails, show a specific incompatibility report rather than producing misleading metrics.

### Matching
Perform class-aware one-to-one matching per image. Use a configurable IoU threshold and a deterministic assignment strategy (Hungarian assignment where available, otherwise a documented deterministic greedy strategy). Compute box IoU and mask IoU separately when both geometries exist.

### Metrics
At the selected operating confidence threshold:
- TP, FP, FN
- Precision, recall, F1
- Per-class and per-image breakdowns
- Matched IoU summaries
- False-positive and false-negative examples

For AP/mAP, retain confidence-ranked predictions and evaluate across the configured IoU thresholds using a documented protocol. Do not derive AP from a single threshold.

### Error categories
- False positive: prediction has no matched ground truth.
- False negative: ground-truth instance has no matched prediction.
- Class mismatch: geometrically matched object but class differs; report according to the selected class-aware or class-agnostic diagnostic mode.
- Localization error: matched class with low overlap.
- Mask-shape error: box match is acceptable but mask overlap is low.
- Duplicate prediction: multiple predictions compete for one ground-truth instance.

Keep the matching policy visible in every report.

## 4. Dataset vs Dataset

### Sample matching priority
1. User-defined stable sample ID.
2. Relative path within the dataset root.
3. Exact content hash.

Never use filename alone as proof of identical content. If matching is ambiguous, show the ambiguity and require a user choice.

### Difference categories
- Added / removed sample
- Same sample, changed bytes
- Same content, changed path
- Image dimension or encoding change
- Added / removed / renamed class
- Added / removed annotation
- Class ID/name change
- Box geometry change
- Polygon/mask change
- Split or metadata change

Show aggregate counts and a per-sample difference table. The inspector should display both images and annotation layers side by side with synchronized zoom/pan.

## 5. Model vs Model

Both models must use the same dataset version and sample manifest. If preprocessing differs, record it and surface it in the comparison.

For each image:
- Detection count delta
- Per-class count delta
- Class disagreement
- Confidence delta for matched instances
- Box displacement and IoU
- Mask IoU
- Unmatched predictions
- Inference latency

Use class-aware instance matching as the primary comparison. Offer a class-agnostic diagnostic view separately. Output disagreement is not an accuracy score.

## 6. Image inspector

Layer stack:
1. Original image
2. Dataset ground truth
3. Model A predictions
4. Model B predictions
5. Difference highlights

Required controls:
- Independent visibility and opacity per layer
- Class filter
- Instance selection
- Fit, 1:1, zoom, pan
- Synchronized multi-panel navigation
- Previous / next sample
- Jump to sample ID
- Details panel with provenance and metrics

Avoid flattening all layers into one raster as the only representation. Pre-rendered composites can be cached for speed, but source geometry must remain independently accessible.

## 7. Reproducibility

Every evaluation/comparison record must include:
- Dataset ID and immutable version ID
- Sample manifest hash
- Annotation source and normalized format version
- Model/checkpoint identity and hash when available
- Adapter and runtime versions
- Device and relevant precision mode
- Preprocessing settings
- Inference retention threshold
- Evaluation confidence threshold
- Matching algorithm and IoU threshold(s)
- Class mapping
- Application and schema versions

Changing any input that affects results creates a new experiment/evaluation revision; it must not silently overwrite previous evidence.
