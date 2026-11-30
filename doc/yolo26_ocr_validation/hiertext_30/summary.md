# HierText OCR word-F1 benchmark

- Images: 30 (evenly spaced, long side 480-1600 px)
- Settings: imgsz=1280, word-level multiset matching within each image
- Reference: Ultralytics YOLO26-Text + PP-OCRv6 ONNX Runtime
- PyTorch: yoloocr.YOLO26OCR

| normalizer | engine | GT words | predicted | TP | word F1 |
|---|---|---|---|---|---|
| ascii | reference | 3244 | 3295 | 2719 | 83.16 |
| ascii | PyTorch | 3244 | 3295 | 2719 | 83.16 |
| unicode | reference | 3245 | 3303 | 2717 | 82.99 |
| unicode | PyTorch | 3245 | 3303 | 2717 | 82.99 |

- Identical predicted-word multisets: 27/30
- Mean time: reference 17.44s, PyTorch 18.74s

## Notes

- Environment: Python 3.11.18, torch 2.15.0+cpu, ultralytics 8.4.220,
  onnxruntime 1.32.0, 24 threads, no GPU.
- This is a 30-image evenly-spaced sample drawn from the same filtered
  HierText validation pool; it is not a subset of the 300-photo sample used
  here for the GT-count estimate (30,349 words). The official 300-photo list
  is not published, so the absolute F1 (83.16) is not directly comparable
  with the official 77.4. The check is that both implementations agree.
- The three images with different word multisets each differ by one word:
  `Voyesa`/`Voyea` (3161527fb4849521), `CNE`/`CNEW` (421bc6bcf8f93f9e),
  `tirmctisa`/`tirctisa` (dcc7fc83654bb950). TP and prediction counts are
  unchanged, so word F1 is identical. These words have recognition confidences
  of about 0.38-0.55 (normal words are usually above 0.9), consistent with a
  low-confidence single-character flip.
