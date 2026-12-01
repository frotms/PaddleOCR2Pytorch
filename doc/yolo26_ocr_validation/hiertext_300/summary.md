# HierText OCR word-F1 benchmark — full 300-image sample

- Images: 300 (evenly spaced by `image_id`, long side 480-1600 px)
- Settings: imgsz=1280, word-level multiset matching within each image
- Reference: Ultralytics YOLO26-Text + PP-OCRv6 ONNX Runtime
- PyTorch: yoloocr.YOLO26OCR

| normalizer | engine | GT words | predicted | TP | word F1 |
|---|---|---|---|---|---|
| ascii | reference | 30,349 | 31,235 | 22,904 | 74.3830 |
| ascii | PyTorch | 30,349 | 31,238 | 22,904 | 74.3793 |
| unicode | reference | 30,392 | 31,265 | 22,894 | 74.2625 |
| unicode | PyTorch | 30,392 | 31,268 | 22,894 | 74.2588 |

- Identical predicted-word multisets: 260/300
- Images with any differing word: 40/300
- Images with different TP or prediction count: 6/300 (per-image TP differs by at most 1,
  prediction count by at most 2; aggregate TP is identical)

Detailed evaluation log (protocol, data, commands, environment, results, difference
analysis): [README.md](README.md). Per-image word-multiset differences:
[mismatches.json](mismatches.json).

## Notes

- Environment: Python 3.11.18, torch 2.15.0+cpu, ultralytics 8.4.220,
  onnxruntime 1.32.0, 32 CPU threads, no GPU.
- The reference and PyTorch engines ran concurrently; the recorded per-image
  times (27.72 s and 42.42 s) include CPU contention and are not performance
  results.
- Ultralytics does not publish the exact 300-photo list. This sample has
  30,349 ASCII ground-truth words versus the 29,543 reported by Ultralytics,
  so 74.3830 is not directly comparable with the official 77.4. The
  acceptance check is the agreement between the two implementations on the
  same images: word F1 differs by 0.0036 points and aggregate TP is equal.
- The 40 differing images are dominated by low-confidence recognition flips
  (typically one reference-only and one PyTorch-only word); six images also
  differ in TP/prediction count, but only by at most one true positive.
  Sampled differing words have recognition confidences of about 0.4-0.77; the
  image with the most differences (7de2f5cff1aee947, 23 words) has a mean
  recognition confidence of 0.54.
- COCO-Text is training data in the official recipe and has no published
  Ultralytics accuracy table.
