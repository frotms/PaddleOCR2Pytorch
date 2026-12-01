# YOLO26-Text + PP-OCRv6 differential validation

- Detector: `yolo26n-text.pt` -> `ptocr_yolo26n-text.pth`
- Recognizer: ONNX Runtime `PP-OCRv6_medium_rec.onnx` -> PyTorch `ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth`
- Settings: imgsz=1280, conf=0.25, iou=0.5, max_det=1000

## Model-level numerical agreement

- Detector raw output max abs diff: 0.000e+00
- PP-OCRv6 logits max abs diff: 5.484e-06

## End-to-end pipeline

| metric | value |
| --- | --- |
| images | 56 |
| words_ours | 1963 |
| words_ref | 1963 |
| detection_precision | 1.000000 |
| detection_recall | 1.000000 |
| detection_f1 | 1.000000 |
| text_precision | 1.000000 |
| text_recall | 1.000000 |
| text_f1 | 1.000000 |
| char_similarity_mean | 1.000000 |
| rec_conf_mae_mean | 0.000000 |
| det_conf_mae_mean | 0.000000 |
| line_mismatch_total | 0 |
| images_all_text_exact | 56 |
| polygon_iou_mean | 1.000000 |
| polygon_iou_min | 1.000000 |
| ours_seconds_mean | 6.331610 |
| ref_seconds_mean | 5.876392 |
