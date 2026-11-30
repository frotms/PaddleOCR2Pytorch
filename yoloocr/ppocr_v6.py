# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""PP-OCRv6 text-line recognizer backed by the PytorchOCR port.

This reproduces the recognition half of Ultralytics' OCR solution, which runs
``PP-OCRv6_medium_rec.onnx`` on ONNX Runtime.  Here the same weights are loaded
into the pure PyTorch ``PytorchOCR`` network built from
``configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml``.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import yaml

from pytorchocr.modeling.architectures.base_model import BaseModel

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CONFIG = os.path.join(_REPO_ROOT, "configs", "rec", "PP-OCRv6", "PP-OCRv6_medium_rec.yml")


def load_architecture(config_path, character_dict_path=None):
    """Load a rec architecture, filling MultiHead output sizes from the dict."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    arch = cfg["Architecture"]
    if arch.get("Head", {}).get("name") == "MultiHead" and "out_channels_list" not in arch["Head"]:
        dict_path = character_dict_path or os.path.join(
            _REPO_ROOT, cfg["Global"].get("character_dict_path", "pytorchocr/utils/dict/ppocrv6_dict.txt")
        )
        with open(dict_path, encoding="utf-8") as f:
            characters = [line.rstrip("\r\n") for line in f]
        if cfg["Global"].get("use_space_char", True):
            characters.append(" ")
        char_num = len(characters) + 1  # blank
        arch["Head"]["out_channels_list"] = {
            "CTCLabelDecode": char_num,
            "SARLabelDecode": char_num + 2,
            "NRTRLabelDecode": char_num + 3,
        }
    return arch, cfg


class PPOCRv6Recognizer:
    """Read BGR text-line crops with a converted PP-OCRv6 PyTorch model.

    Args:
        model_path: PyTorch state dict (``ptocr_v6_rec_*.pth``) from
            ``converter/ppocr_v6_rec_converter.py``.
        config_path: PP-OCRv6 rec YAML config.
        device: Torch device string.
        batch_size: Width-sorted batch size (Ultralytics uses 8).
        max_width: Maximum resized crop width.
        optimize: Apply TorchScript ``optimize_for_inference`` (CPU speed-up).
    """

    def __init__(self, model_path, config_path=None, device="cpu", batch_size=8, max_width=3200, optimize=True):
        self.config_path = config_path or _DEFAULT_CONFIG
        self.arch, cfg = load_architecture(self.config_path)
        self.net = BaseModel(self.arch)
        state = torch.load(model_path, map_location="cpu")
        result = self.net.load_state_dict(state, strict=False)
        unexpected = [k for k in result.unexpected_keys if k]
        if unexpected:
            raise RuntimeError(f"Unexpected PP-OCRv6 weights: {unexpected[:5]}")
        # The inference-only export drops the auxiliary GTC/NRTR branch.
        bad_missing = [k for k in result.missing_keys if not k.startswith(("head.before_gtc.", "head.gtc_head."))]
        if bad_missing:
            raise RuntimeError(f"Missing PP-OCRv6 weights: {bad_missing[:5]}")
        self.net.eval()
        self.device = torch.device(device)
        self.net.to(self.device)
        if optimize:
            # Trace/optimise on the target device: freezing inlines weights, so
            # moving a frozen module across devices is not reliable.
            try:
                with torch.inference_mode():
                    example = torch.zeros(1, 3, 48, 400, device=self.device)
                    traced = torch.jit.trace(self.net, example, strict=False)
                    self.net = torch.jit.optimize_for_inference(traced)
            except Exception:
                # Keep the eager module already on the target device.
                pass
        self.batch_size = int(batch_size)
        self.max_width = int(max_width)

        dict_path = os.path.join(_REPO_ROOT, cfg["Global"].get("character_dict_path"))
        with open(dict_path, encoding="utf-8") as f:
            alphabet = [line.rstrip("\r\n") for line in f]
        self.characters = ["", *alphabet, " "] if cfg["Global"].get("use_space_char", True) else ["", *alphabet]

    @torch.inference_mode()
    def __call__(self, crops):
        """Recognize BGR crops, returning ``[(text, confidence), ...]``."""
        if not len(crops):
            return []
        lines = []
        for crop in crops:
            if crop.shape[0] >= 1.5 * crop.shape[1]:  # read tall crops sideways
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            width = min(self.max_width, max(1, round(48 * crop.shape[1] / crop.shape[0])))
            lines.append(cv2.resize(crop, (width, 48)).transpose(2, 0, 1).astype(np.float32) / 127.5 - 1)

        order = sorted(range(len(lines)), key=lambda i: lines[i].shape[2])
        reads = [("", 0.0)] * len(lines)
        for start in range(0, len(order), self.batch_size):
            indices = order[start : start + self.batch_size]
            x = np.zeros(
                (len(indices), 3, 48, max(320, lines[indices[-1]].shape[2])), dtype=np.float32
            )
            for j, i in enumerate(indices):
                x[j, :, :, : lines[i].shape[2]] = lines[i]
            probs = self.net(torch.from_numpy(x).to(self.device)).cpu().numpy()
            ids_all = probs.argmax(-1)
            scores_all = probs.max(-1)
            for j, i in enumerate(indices):
                ids, scores = ids_all[j], scores_all[j]
                keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
                reads[i] = (
                    "".join(self.characters[c] for c in ids[keep]),
                    float(scores[keep].mean()) if keep.any() else 0.0,
                )
        return reads
