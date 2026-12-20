# Product cutout validation set

Two real product cutout images copied from the e-con product-application asset library: orange and Coke bottle. Ground-truth instance masks are derived from the source PNG alpha channel (alpha ≥ 128), and stored as COCO compressed RLE. Labels use the corresponding Ultralytics COCO class IDs (`orange` 49, `bottle` 39) to allow direct evaluation against the pretrained COCO checkpoint. This is a small product cutout smoke-validation set, not a substitute for a camera-captured test set.
