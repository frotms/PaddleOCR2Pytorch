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
`ultralytics.solutions.OCR` reading-order logic. Those files and the
YOLO26-Text weights are derived from AGPL-3.0 material and must be treated as
AGPL-3.0.

The branch-level license notice is in [BRANCH_LICENSE.md](BRANCH_LICENSE.md).

## License boundary in this branch

This branch is **mixed-license**. The AGPL-3.0 component is isolated as:

- `yoloocr/` — it has its own [`yoloocr/LICENSE`](yoloocr/LICENSE) (AGPL-3.0)
  and [`yoloocr/README.md`](yoloocr/README.md);
- `configs/yolo26_text/` architecture files;
- the converter and entry points that link the component:
  `converter/yolo26_text_converter.py`, `tools/infer/predict_yolo26_ocr.py`,
  `tools/validation/yolo26_ocr_diff.py`,
  `tools/validation/hiertext_ocr_benchmark.py`;
- the converted `yolo26*-text` weights when distributed (they are not committed).

Everything outside that boundary, including `pytorchocr/`, the PP-OCRv6
conversion scripts/configs and `ptstructure/`, remains Apache-2.0 under the
root [`LICENSE`](LICENSE). The root Apache-2.0 license does not relicense the
AGPL-3.0 component.

A git branch is not a licensing boundary. If this branch is published, merged,
or packaged, the AGPL-3.0 obligations attach to the component files wherever
they go. Keeping `main` free of the component requires not merging these files
into it (or publishing the component separately).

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

The **current branch strategy is isolation** (option 3): `yoloocr/` and the
files/weights listed above form a self-contained AGPL-3.0 component, while the
rest of the repository stays Apache-2.0. Other options remain available:

1. **Distribute the combined work under AGPL-3.0** instead: this would require
   replacing the root Apache-2.0 license and satisfying AGPL source and
   network-use obligations for the whole distribution.
2. **Obtain a commercial Ultralytics license** and distribute under the
   repository's existing terms.
3. **Isolate the AGPL component** (current strategy) in a separate
   repository/process; obtain a legal opinion on whether the integration
   remains a combined work.
4. **Replace the AGPL detector** with a permissively licensed text detector and
   keep only the Apache-2.0 PP-OCRv6 recognizer.

See [doc/doc_ch/YOLO26_OCR_Pytorch.md](doc/doc_ch/YOLO26_OCR_Pytorch.md)
for details.
