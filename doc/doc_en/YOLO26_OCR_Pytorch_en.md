# Pure PyTorch port of Ultralytics YOLO26-Text + PP-OCRv6 OCR

> Port of the Ultralytics **YOLO26-Text (OBB detection) + PaddleOCR PP-OCRv6**
> OCR solution to pure PyTorch. The runtime no longer needs `ultralytics` or
> `onnxruntime`; recognition reuses the PP-OCRv6 PyTorch port already in this
> repository.

The detailed Chinese guide is [doc/doc_ch/YOLO26_OCR_Pytorch.md](../doc_ch/YOLO26_OCR_Pytorch.md).

## What was ported

The original Ultralytics solution combines:

- **Detection**: YOLO26-Text (`yolo26n/s/m/l/x-text.pt`), an oriented
  bounding-box detector trained on COCO-Text + HierText word annotations;
- **Recognition**: PaddleOCR PP-OCRv6_medium_rec running on ONNX Runtime;
- **Post-processing**: word-level reading, page-rotation estimation,
  0°/180° disambiguation, line grouping and reading order.

This port replaces both stages with PyTorch:

| | Original | This repository |
|---|---|---|
| Detector | Ultralytics `.pt` | standalone model in `yoloocr/yolo26_text.py` |
| Recognizer | PP-OCRv6 `.onnx` + ONNX Runtime | PP-OCRv6 PyTorch (`pytorchocr`) |
| Runtime deps | `ultralytics`, `onnxruntime` | `torch`, `opencv-python`, `pyyaml` |
| Conversion deps | — | `ultralytics` only to read the `.pt` checkpoint |

## Conversion

```bash
# 1. Download
wget https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-text.pt
wget https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams

# 2. Detector: Ultralytics .pt -> PyTorch .pth
python converter/yolo26_text_converter.py \
    --src_model_path=yolo26x-text.pt \
    --yaml_path=configs/yolo26_text/yolo26x-text.yml \
    --save_path=ptocr_yolo26x-text.pth --verify

# 3. Recognizer: PP-OCRv6 .pdparams -> PyTorch .pth
python converter/ppocr_v6_rec_converter.py \
    --yaml_path=configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --src_model_path=PP-OCRv6_medium_rec_pretrained.pdparams
```

The detector conversion reports `max=0.000e+00` against the Ultralytics model
(raw output, before Conv+BN fusion). The PP-OCRv6 logits differ from the ONNX
Runtime model by at most ~5e-6.

## Inference

```bash
python tools/infer/predict_yolo26_ocr.py \
    --image_dir=doc/imgs_en \
    --det_model_path=ptocr_yolo26x-text.pth \
    --rec_model_path=ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --save_json=output/yolo26_ocr --save_img=output/yolo26_ocr
```

```python
import cv2
from yoloocr import YOLO26OCR

ocr = YOLO26OCR(
    "ptocr_yolo26x-text.pth", "configs/yolo26_text/yolo26x-text.yml",
    "ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth",
)
for word in ocr(cv2.imread("page.jpg")):
    print(word["line"], word["text"], word["confidence"])
```

Defaults follow Ultralytics OCR: `imgsz=1280`, `conf=0.25`, rotated NMS
`iou=0.5`, `max_det=1000`, word crops 48 px high, width-sorted batches of 8.

## Validation

`tools/validation/yolo26_ocr_diff.py` runs the original Ultralytics solution
and this PyTorch pipeline on the same images and reports detection/text P/R/F1,
polygon IoU, character similarity and line-number agreement.

Example:

```bash
python tools/validation/yolo26_ocr_diff.py \
    --images /path/to/images \
    --det_pt yolo26x-text.pt \
    --det_pth ptocr_yolo26x-text.pth \
    --det_cfg configs/yolo26_text/yolo26x-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --out validation/yolo26x-text
```

Results are written as `summary.json`, `summary.md`, and per-image reference /
PyTorch JSON.

Reported results (CPU, 24 threads, 2026-11-28):

| detector | images | words (ours/ref) | detection F1 | text F1 | line mismatches | images with exact text |
|---|---|---|---|---|---|---|
| yolo26n-text | 56 | 1963/1963 | 1.000000 | 1.000000 | 0 | 56 |
| yolo26x-text | 13 | 648/648 | 1.000000 | 1.000000 | 0 | 13 |

The detector's raw output matches Ultralytics exactly (`0.0` max abs diff before
Conv+BN fusion); PP-OCRv6 logits differ from ONNX Runtime by at most `5.5e-6`.
See [doc/yolo26_ocr_validation/README.md](../yolo26_ocr_validation/README.md)
for the full tables and the Chinese guide for method details.

## Licence

YOLO26-Text and the Ultralytics OCR post-processing logic are **AGPL-3.0**.
The corresponding code in `yoloocr/` is a re-implementation of their inference
path; comply with AGPL-3.0 when using or redistributing it. PaddleOCR and
PP-OCRv6 are Apache-2.0.

## References

1. Ultralytics, *YOLO OCR – Scene Text Detection and Recognition with YOLO26*:
   https://docs.ultralytics.com/guides/ocr/
2. Ultralytics blog, *OCR in Python with Ultralytics YOLO26*:
   https://www.ultralytics.com/blog/yolo-ocr-python
3. Ultralytics repository: https://github.com/ultralytics/ultralytics
4. `ultralytics/solutions/ocr.py`:
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/solutions/ocr.py
5. YOLO26 docs: https://docs.ultralytics.com/models/yolo26
6. YOLO26-Text assets (v8.4.0):
   https://github.com/ultralytics/assets/releases/tag/v8.4.0
7. Rotated NMS / ProbIoU:
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/nms.py
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/metrics.py
8. ProbIoU paper: https://arxiv.org/pdf/2106.06072v1.pdf
9. PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR
10. PP-OCRv6:
    https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.md
11. PP-OCRv6_medium_rec: https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec
12. PytorchOCR: https://github.com/frotms/PaddleOCR2Pytorch
13. PP-OCRv6 porting guide: [skills/PP-OCRv6_porting_guide.md](../../skills/PP-OCRv6_porting_guide.md)
14. Ultralytics AGPL-3.0 license:
    https://github.com/ultralytics/ultralytics/blob/main/LICENSE
