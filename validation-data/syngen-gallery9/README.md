# SynView validation dataset

Nine 1280×720 RGB images copied from the existing SynGen `environment_gallery_9` output. The paired 16-bit instance maps were converted to COCO instance-segmentation RLE annotations for the visible `iyzu_box` targets (36 instances total). This is synthetic rendered validation data, not a real camera dataset.

`ground-truth-roundtrip.predictions.json` is a deterministic perfect-prediction fixture generated from the annotations to test the evaluator's COCO RLE and mAP pipeline. It is **not model inference** and must not be used as a model benchmark.
