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
| Runtime deps | `ultralytics`, `onnxruntime` | `torch`, `numpy`, `opencv-python`, `PyYAML` |
| Conversion deps | — | `ultralytics` only to read the `.pt` checkpoint |

Dependencies are pinned in [`requirements.txt`](../../requirements.txt). Pure
PyTorch inference needs only `torch`, `numpy`, `opencv-python` and `PyYAML`;
`ultralytics`, `onnxruntime` and `shapely` are for conversion and differential
validation:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` was verified in a fresh Python 3.11.18 venv on 2026-12-02:
all dependencies installed; with no PaddlePaddle, the pickle fallback converted
PP-OCRv6 weights bit-identically to the validated model (418 keys, max diff
0.0), and a one-image differential gave text F1 = 1.0. Transitive dependencies
are not fully pinned, so recognition confidence MAE (~2e-6) and polygon IoU
(~1e-11) can differ in the last bits. The pickle fallback is only for trusted
official model files: `pickle.load` can execute arbitrary code.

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

**Accuracy summary**

| Validation | Result |
|---|---|
| 56-image differential (n / x) | **56/56** exact text; detection/text F1 = **1.0**; polygon IoU min **1.000000**; recognition/detection confidence MAE = **0** |
| HierText 300 images | **300/300** identical words; ASCII word F1 **74.3830**, Unicode **74.2625** (same for both pipelines) |
| Model level | detector raw output max diff **0.0**; PP-OCRv6 logits max diff **5.48e-6** |

Details in 8.1-8.4. The official HierText 77.4 uses a different, unpublished
300-photo list and is not directly comparable with 74.3830.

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

Reported results (CPU, 8 threads, 2026-12-01):

| detector | images | words (ours/ref) | detection F1 | text F1 | line mismatches | images with exact text |
|---|---|---|---|---|---|---|
| yolo26n-text | 56 | 1963/1963 | 1.000000 | 1.000000 | 0 | 56 |
| yolo26x-text | 56 | 1889/1889 | 1.000000 | 1.000000 | 0 | 56 |

The detector's raw output matches Ultralytics exactly (`0.0` max abs diff before
Conv+BN fusion); PP-OCRv6 logits differ from ONNX Runtime by at most `5.5e-6`.
End-to-end, polygon IoU minimum is `1.000000` and recognition/detection
confidence MAE is `0`. See
[doc/yolo26_ocr_validation/README.md](../yolo26_ocr_validation/README.md)
for the full tables and the Chinese guide for method details.

### Ultralytics HierText benchmark

The Ultralytics OCR guide benchmarks 300 HierText validation photos (long side
480-1600 px) with word F1: lowercase, letters/digits only, length >= 2, multiset
matching within each image. The official YOLO26x-Text + PP-OCRv6 result is 77.4
at `imgsz=1280`. `tools/validation/hiertext_ocr_benchmark.py` reproduces the
protocol on a deterministic evenly-spaced sample. Ultralytics does not publish
the exact 300-photo list, so the 300-photo sample used here differs (30,349
ground-truth words vs 29,543 reported).

A full 300-image run on CPU was completed for both engines:

- ASCII normalisation: 30,349 ground-truth words; reference and PyTorch both
  predict 31,235 words with 22,904 true positives (**word F1 74.3830**);
- Unicode normalisation: both 74.2625 (31,265 predicted / 22,894 TP);
- **300/300 images have identical predicted-word multisets**; no image differs
  in TP or prediction count;
- for bit-exact alignment, the detector enables the same **channels_last**
  layout as Ultralytics' `AutoBackend` and folds Conv+BN with the same
  `fuse_conv_bn_weights`; bit-exact comparison uses `--threads 8` to match the
  reference. Details in
  [doc/yolo26_ocr_validation/hiertext_300/README.md](../yolo26_ocr_validation/hiertext_300/README.md)
  section 7;
- timings: reference 27.72 s/image, PyTorch 23.30 s/image, from separate runs
  with other CPU-heavy work on the host, so they are not a controlled
  performance result.

The sample is not the official 300-photo list (30,349 ground-truth words here
vs 29,543 reported), so **74.3830 is not directly comparable with the official
77.4**. The acceptance check is the agreement between the two implementations
on the same images: **exactly equal on all 300**. Per-image results and the
detailed protocol, checksums, commands, environment and numerical alignment notes
are in [doc/yolo26_ocr_validation/hiertext_300/](../yolo26_ocr_validation/hiertext_300/).
COCO-Text is training data in the official recipe and has no published
Ultralytics accuracy table.

## GPU notes

The validation environment had no GPU, so the CUDA paths were reviewed
statically but not benchmarked. The detector head strides are a non-persistent
buffer (moved by `.to(device)`), anchor generation uses the feature-map device,
empty NMS tensors use the input device, and all NumPy conversions are preceded
by `.cpu()`. The recognizer traces/freezes on the target device and falls back to
eager mode if TorchScript optimisation fails. FP32 is used; no FP16 switch is
provided.

## Licence

This branch uses **mixed licensing with directory-level isolation**.
`yoloocr/` is a separate **AGPL-3.0** component with its own
[`yoloocr/LICENSE`](../../yoloocr/LICENSE); `configs/yolo26_text/`, the
converter, the entry points/validation scripts that import `yoloocr`, and the
YOLO26-Text weights when distributed belong to that component. The rest of the
repository, including `pytorchocr/` and PP-OCRv6, remains Apache-2.0 under the
root `LICENSE`. The root Apache-2.0 license does not relicense the AGPL
component. PaddleOCR and PP-OCRv6 are Apache-2.0.

A git branch is not a licensing boundary: the AGPL obligations follow those
files and weights wherever they are distributed. Publishing, merging, or
packaging this branch does not make the component Apache-2.0. To keep `main`
free of the component, do not merge these files into it or publish the
component separately. Distributing the combined work under AGPL-3.0 would
require changing the root license and meeting AGPL source/network terms. See
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) for the inventory and
other compliance options.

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
15. HierText dataset: https://github.com/google-research-datasets/hiertext
16. Scene Text OBB dataset: https://docs.ultralytics.com/datasets/obb/scene-text/
17. COCO-Text: https://bgshih.github.io/cocotext/
18. Third-party notices: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)
