# HierText OCR word-F1 benchmark — full 300-image sample

- Images: 300 (evenly spaced by `image_id`, long side 480-1600 px)
- Settings: imgsz=1280, word-level multiset matching within each image
- Reference: Ultralytics YOLO26-Text + PP-OCRv6 ONNX Runtime
- PyTorch: yoloocr.YOLO26OCR
- Detector: Conv+BN fused with `fuse_conv_bn_weights`; `channels_last` on x86 CPU;
  torch threads = 8 (matches `ultralytics.solutions.OCR`)

| normalizer | engine | GT words | predicted | TP | word F1 |
|---|---|---|---|---|---|
| ascii | reference | 30,349 | 31,235 | 22,904 | 74.3830 |
| ascii | PyTorch | 30,349 | 31,235 | 22,904 | 74.3830 |
| unicode | reference | 30,392 | 31,265 | 22,894 | 74.2625 |
| unicode | PyTorch | 30,392 | 31,265 | 22,894 | 74.2625 |

- Identical predicted-word multisets: **300/300**
- Images with any differing word: **0/300**
- Images with different TP or prediction count: **0/300**

## Notes

- Environment: Python 3.11.18, torch 2.15.0+cpu, ultralytics 8.4.220,
  onnxruntime 1.32.0, 8 torch threads, no GPU, x86 CPU with MKLDNN.
- After matching the reference's detector memory format (`channels_last`) and
  Conv+BN fusion routine, the two pipelines produce byte-identical text on all
  300 images in both ASCII and Unicode normalisation.
- Mean time: reference 27.72 s/image, PyTorch 23.30 s/image. The engines ran in
  separate processes at different times with another CPU-heavy workload on the
  host, so these timings are not a controlled performance comparison.
- Ultralytics does not publish the exact 300-photo list. This sample has
  30,349 ASCII ground-truth words versus the 29,543 reported by Ultralytics,
  so 74.3830 is not directly comparable with the official 77.4. The
  acceptance check is the agreement between the two implementations on the
  same images: **exactly equal on all 300**.
- The root cause of the earlier (pre-fix) differences and the experiments that
  isolated it are documented in [README.md](README.md) section 7.4.
- COCO-Text is training data in the official recipe and has no published
  Ultralytics accuracy table.
