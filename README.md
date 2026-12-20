# SynView — SegTest Studio

SynView is the native desktop workspace for inspecting computer-vision datasets and evaluating model outputs. The first product integration is SegTest.

> Status: product and architecture foundation. The GitHub repository was empty when this document was created; this commit establishes the product contract before implementation. Do not treat the UI or runtime as implemented yet.

## Product goals

- Browse datasets as datasets: images, annotations, classes, metadata, splits, and data quality.
- Run existing SegTest model adapters without rewriting inference code.
- Compare dataset ground truth against model predictions.
- Compare two datasets and compare multiple models on the same image set.
- Inspect any image at full resolution with synchronized image, annotation, and prediction layers.
- Preserve reproducible experiment records and export evidence-backed reports.

## Primary navigation

1. **Overview** — workspace summary, recent datasets, recent experiments, runtime status.
2. **Datasets** — import, browse, inspect, validate, and compare datasets.
3. **Models** — registered model configurations, adapter/runtime status, checkpoints.
4. **Experiments** — run inference, monitor jobs, inspect history and artifacts.
5. **Compare** — dataset↔dataset, model↔dataset, and model↔model comparisons.
6. **Reports** — export comparison tables, visual evidence, and machine-readable results.

## Comparison modes

| Mode | Inputs | What it answers |
|---|---|---|
| Dataset vs Dataset | Dataset A, Dataset B | What changed in images, labels, classes, splits, and annotations? |
| Model vs Dataset | Dataset ground truth, one model run | How well does the model match labelled ground truth? |
| Model vs Model | Two or more model runs on the same image IDs | Where do model outputs differ, and what are the latency/resource trade-offs? |

Ground-truth metrics (precision, recall, F1, AP, box IoU, mask IoU) are only calculated when compatible annotations exist. Prediction-only comparisons must be labelled as disagreement or output differences, never accuracy.

## Dataset workspace

### Import
- Folder and ZIP import; retain the source path and allow copying into a managed workspace.
- Detect common layouts: COCO JSON, YOLO detection/segmentation, and image-only folders.
- Allow an image-only dataset with no annotations.
- Import a manifest/CSV when supplied; preserve explicit sample order.
- Validate paths, image readability, annotation references, dimensions, class maps, and duplicate content hashes.
- Never modify original images or source annotation files.

### Browse
- Virtualized grid and list views for large datasets.
- Thumbnail previews with lazy decoding and caching.
- Search by filename or stable image ID; filter by split, class, annotation count, dimensions, tags, and validation status.
- Sort by filename, dimensions, object count, class, annotation quality, or comparison metrics.
- Dataset overview: image count, labelled/unlabelled count, class distribution, split distribution, dimensions, duplicates, and invalid samples.
- Annotation overlays and per-image metadata.
- Select samples and create named subsets without copying source images.

### Inspect
- Original image with annotation overlay.
- Toggle boxes, masks, polygons, labels, and instance IDs independently.
- Class visibility, opacity, outline width, zoom/pan, fit-to-view, and pixel dimensions.
- Annotation details: class, instance ID, bbox, area, mask/polygon status, and source annotation reference.
- Navigate previous/next and jump to a sample by ID.

## Model vs Dataset evaluation

- Match predictions to ground truth by image ID and compatible class mapping.
- Use class-aware one-to-one matching; IoU threshold is configurable.
- Report TP, FP, FN, precision, recall, F1, AP/mAP where supported, box IoU, and mask IoU.
- Show per-class and per-image metrics, unmatched instances, confidence, and error categories.
- Separate evaluation threshold from inference retention threshold.
- Make annotation format, class map, matching strategy, IoU threshold, and confidence threshold visible in the experiment record.
- Clearly show when metrics are unavailable because annotations are missing or incompatible.

## Dataset vs Dataset

- Compare sample identity and content hashes.
- Detect added, removed, changed, and duplicate images.
- Compare class names/IDs and class-map changes.
- Compare annotation counts, boxes, masks, polygons, and image dimensions.
- Show per-image visual diffs and annotation overlays.
- Support matching by stable ID, relative path, or content hash; show unmatched samples separately.
- Do not infer that two images are the same solely from filenames.

## Model vs Model

- Run models against the same ordered sample set.
- Compare detection counts, class disagreements, confidence deltas, box displacement, mask overlap, and per-image latency.
- Use class-aware one-to-one instance matching.
- Sort samples by disagreement, count delta, latency delta, or selected metric.
- Keep prediction disagreement separate from ground-truth accuracy.

## Image comparison inspector

Provide synchronized zoom and pan across:
- Original image
- Ground-truth annotations
- Model A predictions
- Model B predictions
- Overlay
- Difference view

The inspector should support layer toggles, opacity, class filtering, instance selection, details panel, and previous/next sample navigation. It must not force users to inspect only pre-rendered annotated images; layers should be independently toggleable.

## Architecture

Use a modular monolith. Keep UI, application services, and domain contracts separated without introducing network services between in-process modules.

- **SynView UI**: Rune-based native interface, navigation, dataset grid, tables, charts, image inspector, dialogs, and status surfaces.
- **Application layer (Rust)**: workspace, dataset, model registry, experiment, comparison, job, and export services.
- **Domain contracts (Rust)**: stable dataset/sample/annotation/prediction/experiment/comparison types.
- **SegTest adapter (Python)**: invoke the existing SegTest package and its YOLO, RF-DETR, and custom adapters. Do not duplicate or rewrite model adapters.
- **Persistence**: SQLite for metadata and experiment indexes; filesystem for original assets, prediction artifacts, thumbnails, and exports.
- **Background jobs**: inference, dataset indexing, thumbnail generation, and large comparisons run off the UI thread with progress/cancellation events.

### Data ownership

- Original dataset assets are immutable.
- Dataset records refer to stable sample IDs and content hashes.
- Annotation sources and normalized annotations are retained separately.
- Predictions are experiment artifacts, not edits to datasets.
- Experiments record dataset version, sample manifest, model/checkpoint identity, adapter/runtime version, device, thresholds, class map, and timing.
- Derived thumbnails and visualizations are disposable caches.

### Workspace layout

```text
workspace/
  workspace.sqlite
  datasets/
    <dataset-id>/
      manifest.json
      source/
      annotations/
  experiments/
    <experiment-id>/
      experiment.json
      predictions/
      metrics/
      visualizations/
  cache/
    thumbnails/
    previews/
  exports/
```

## Core domain entities

- Workspace
- Dataset
- DatasetVersion
- Sample
- AnnotationSet
- Annotation
- ClassDefinition
- ModelDefinition
- ModelArtifact
- Experiment
- PredictionSet
- Prediction
- Evaluation
- Comparison
- Job
- Export

All model outputs must normalize into one model-independent prediction contract. Annotation and prediction contracts should share geometry primitives but retain distinct provenance and semantics.

## Delivery milestones

1. **Foundation** — inspect and integrate the actual SynView/Rune source; pin Rune revision; define domain contracts and workspace storage.
2. **Dataset browser** — folder/ZIP import, format detection, validation, virtualized browsing, image inspector, annotation overlays.
3. **SegTest integration** — model registry, config validation, background inference jobs, progress, cancellation, prediction artifacts.
4. **Model vs Dataset** — ground-truth matching, metrics, error browser, visual inspector.
5. **Model vs Model** — pairwise/multi-model disagreement analysis and latency comparisons.
6. **Dataset vs Dataset** — image/annotation change detection and visual diffs.
7. **Reports** — HTML/CSV/JSON export with image evidence and reproducibility metadata.

## First usable milestone

A user can import a labelled dataset, browse and inspect its annotations, select a SegTest model configuration, run inference, compare predictions against ground truth, sort images by worst errors, and open any sample in the layered inspector.

## Engineering constraints

- Pin Rune to an exact tested revision; do not track a moving development branch.
- Verify Rune's image rendering, virtualization, and Linux packaging against the actual target environment.
- Never perform inference, full-resolution decoding, or large metric calculations in the UI frame loop.
- Use lazy loading, bounded caches, and virtualized collections.
- Keep dataset annotations, model predictions, and visual presentation as separate layers.
- Never report accuracy metrics without ground truth.
- Never claim a feature or test is complete until it is implemented and verified.
