# SynView validation assets

- `syngen-gallery9/`: nine 1280×720 synthetic RGB scenes and 36 COCO RLE target masks converted from existing SynGen `environment_gallery_9` output.
- `syngen-gallery9/ground-truth-roundtrip.predictions.json`: deterministic perfect-prediction fixture; evaluator plumbing only.
- `product-cutouts/`: two real e-con product cutout images (orange and Coke bottle) with masks derived from source PNG alpha channels.
- `product-cutout-validation.yaml`: single-checkpoint inference configuration.
- `product-cutouts-real-model-comparison.yaml`: compares two distinct official pretrained checkpoints, YOLOv8n-Seg and YOLOv8s-Seg, on the same two product images.
- `model-inference-report.json`: runtime, checkpoint and two-model comparison results.
- `model-evaluation.json` and `product-cutout-evaluation.json`: evaluator reports from earlier smoke runs.
- `checkpoints/` and generated `runs/` are local-only and ignored by Git.

The two-model smoke run measured mean matched mask IoU 0.847544 and mask disagreement 0.152456 between YOLOv8n-Seg and YOLOv8s-Seg. Ground-truth mask IoU was 0.873065 for the nano model and 0.904160 for the small model. The dataset has only two isolated product cutouts, not camera-captured scenes, so these values demonstrate the workflow rather than establish production accuracy.
