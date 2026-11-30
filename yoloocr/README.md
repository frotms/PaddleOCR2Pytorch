# yoloocr — AGPL-3.0 component

This directory is a **separate AGPL-3.0 component** of PaddleOCR2Pytorch. It is
not covered by the repository's root Apache-2.0 license.

## What is here

- `yolo26_text.py`: pure PyTorch implementation of the Ultralytics YOLO26-Text
  OBB detector, inference head, rotated NMS and box utilities.
- `ppocr_v6.py`: recognition wrapper that runs the PP-OCRv6 network from
  `pytorchocr` on PyTorch.
- `ocr.py`: port of the `ultralytics.solutions.OCR` reading-order pipeline
  (rotation inference, 0°/180° disambiguation, line grouping, cropping).
- `LICENSE`: the GNU Affero General Public License v3.0.

The converted YOLO26-Text weights (for example `ptocr_yolo26x-text.pth`) are
part of this component even though they are not committed to the repository.
The `configs/yolo26_text/` architecture files, the converter
`converter/yolo26_text_converter.py`, and scripts that import `yoloocr`
(`tools/infer/predict_yolo26_ocr.py`, `tools/validation/yolo26_ocr_diff.py`,
`tools/validation/hiertext_ocr_benchmark.py`) are distributed with this
component and are treated as AGPL-3.0 as well.

Everything outside that boundary — in particular `pytorchocr/`, the PP-OCRv6
conversion scripts and configs, and `ptstructure/` — remains Apache-2.0 as
described by the root `LICENSE`.

## Provenance

The detector architecture, YOLO26-Text weights, and the OCR post-processing
algorithm come from [Ultralytics](https://github.com/ultralytics/ultralytics),
which is licensed under AGPL-3.0. This directory re-implements their inference
path in plain PyTorch. PP-OCRv6 and the `pytorchocr` code it uses come from
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and are Apache-2.0.

## Compliance

If you distribute this directory, the converted YOLO26-Text weights, or a
program that links them, you must comply with AGPL-3.0. Running the code as a
network service may also trigger AGPL section 13 (source offer). If AGPL-3.0
is not acceptable, obtain a commercial license from Ultralytics or replace the
detector with a permissively licensed one; see
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

A git branch is not a licensing boundary: these obligations attach to the files
above wherever they are distributed — on this branch, after a merge, or in a
package. The rest of the repository remains Apache-2.0 only while this
component stays separable and the combining terms are met.

This notice is technical information, not legal advice.
