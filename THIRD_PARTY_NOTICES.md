# Third-party notices / 第三方许可证说明

This file inventories the third-party components used by the YOLO26-Text +
PP-OCRv6 OCR port. It is a technical notice, not legal advice.

## Components

| Component | Source | License | Where |
|---|---|---|---|
| YOLO26-Text architecture, weights, and OCR post-processing | [Ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | `yoloocr/yolo26_text.py`, `yoloocr/ocr.py`, `configs/yolo26_text/`, converted `yolo26*-text` weights |
| PP-OCRv6 model and recognition algorithm | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Apache-2.0 | `pytorchocr/`, `configs/rec/PP-OCRv6/`, `converter/ppocr_v6_rec_converter.py` |
| Repository code not listed above | frotms/PaddleOCR2Pytorch | Apache-2.0 | repository root |

`yoloocr/` re-implements the Ultralytics YOLO26-Text inference graph and the
`ultralytics.solutions.OCR` reading-order logic. Although this repository is
distributed under Apache-2.0, those files and the YOLO26-Text weights are
derived from AGPL-3.0 material and must be treated as AGPL-3.0.

## Benchmark datasets

| Dataset | License | Use |
|---|---|---|
| [HierText](https://github.com/google-research-datasets/hiertext) annotations | CC BY-SA 4.0 | word-level benchmark ground truth |
| HierText images (Open Images) | Open Images terms; individual images CC BY 2.0 in general | benchmark images |
| [COCO-Text](https://bgshih.github.io/cocotext/) annotations | CC BY 4.0 | training data reference only; no official Ultralytics accuracy table |
| COCO images | COCO image terms | training data reference only |

The benchmark uses locally downloaded copies of these datasets; no dataset
files are committed to this repository.

## Compliance options

The final license strategy is a project decision. Options include:

1. **Distribute the combined work under AGPL-3.0** and satisfy its source and
   network-use obligations.
2. **Obtain a commercial Ultralytics license** and distribute under the
   repository's existing terms.
3. **Isolate the AGPL component** in a separate repository/process and obtain a
   legal opinion on whether the integration is a combined work.
4. **Replace the AGPL detector** with a permissively licensed text detector and
   keep only the Apache-2.0 PP-OCRv6 recognizer.

See [doc/doc_ch/YOLO26_OCR_Pytorch.md](doc/doc_ch/YOLO26_OCR_Pytorch.md)
for details.
