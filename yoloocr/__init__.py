# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""Pure PyTorch implementation of the Ultralytics YOLO26-Text + PP-OCRv6 OCR pipeline.

The detector is converted from an Ultralytics ``yolo26*-text.pt`` checkpoint into a
plain ``state_dict`` used by the modules in :mod:`yoloocr.yolo26_text`.  The
recognizer reuses the PP-OCRv6 network already ported to ``pytorchocr``.  Neither
Ultralytics nor ONNX Runtime is required at inference time.
"""

from .yolo26_text import YOLO26Text, YOLO26TextDetector
from .ppocr_v6 import PPOCRv6Recognizer
from .ocr import YOLO26OCR

__all__ = ["YOLO26Text", "YOLO26TextDetector", "PPOCRv6Recognizer", "YOLO26OCR"]
