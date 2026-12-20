# SynView validation assets

- `syngen-gallery9/`: nine 1280×720 synthetic RGB scenes and 36 COCO RLE target masks converted from existing SynGen `environment_gallery_9` output.
- `syngen-gallery9/ground-truth-roundtrip.predictions.json`: deterministic perfect-prediction fixture; evaluator plumbing only.
- `product-cutouts/`: two real product cutout images copied from the e-con product-application assets (orange and Coke bottle). Ground-truth instance masks are derived from their source PNG alpha channels and saved as COCO RLE. This is real product imagery, but not a camera-captured dataset.
- `product-cutout-validation.yaml`: SegTest inference config for the actual pretrained YOLOv8n-Seg COCO checkpoint.
- `model-inference-report.json`: hardware, runtime, checkpoint hash, synthetic smoke test and product-cutout evaluation summary.
- `model-evaluation.json` and `product-cutout-evaluation.json`: full model evaluation outputs.
- `checkpoints/` and `runs/` are local-only and ignored by Git.

The actual model completed inference on both datasets. On the two product cutouts, the orange was detected with a matched mask IoU of 0.880564; the bottle was missed and additional COCO classes produced false positives. This is a small smoke benchmark only. A larger camera-captured dataset is still required before claiming production accuracy.
