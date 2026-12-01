# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""Word-level OCR pipeline: YOLO26-Text detection + PP-OCRv6 recognition.

This is a PyTorch port of ``ultralytics.solutions.OCR`` (reading-order logic,
page-rotation inference, 0/180 disambiguation and line grouping).  Text is read
word by word, exactly like the reference solution.

Note:
    The ported OCR logic originates from Ultralytics (AGPL-3.0); comply with
    that license when using or redistributing it.
"""

from __future__ import annotations

import cv2
import numpy as np

from .ppocr_v6 import PPOCRv6Recognizer
from .yolo26_text import YOLO26TextDetector, xywhr2xyxyxyxy


def xyxyxyxy2xywhr(polygons):
    """Convert (N, 4, 2) corners to canonical (N, 5) ``[cx, cy, w, h, angle]``.

    Mirrors ``ultralytics.utils.ops.xyxyxyxy2xywhr``: ``cv2.minAreaRect`` is
    used, ``w`` is the long side and ``angle`` is in ``[-pi/4, 3pi/4)``.
    """
    points = np.asarray(polygons, dtype=np.float32)
    rboxes = []
    for pts in points:
        (cx, cy), (w, h), angle = cv2.minAreaRect(pts.reshape(-1, 2))
        theta = angle / 180 * np.pi
        if w < h:
            w, h = h, w
            theta += np.pi / 2
        while theta >= 3 * np.pi / 4:
            theta -= np.pi
        while theta < -np.pi / 4:
            theta += np.pi
        rboxes.append([cx, cy, w, h, theta])
    return np.asarray(rboxes, dtype=np.float64).reshape(-1, 5)


def crop_rotated_box(corners, image):
    """Rectify one rotated box from ``image`` (Ultralytics ``save_one_box`` OBB path)."""
    p = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    # Rotate the corner order so the top edge spans furthest to the right.
    p = np.roll(p, 2 - int((np.roll(p[:, 0], 1) - p[:, 0]).argmax()), 0)
    w, h = (max(round(float(np.linalg.norm(p[0] - p[i]))), 1) for i in (3, 1))
    M = cv2.getAffineTransform(p[:3], np.float32([[w, h], [w, 0], [0, 0]]))
    return cv2.warpAffine(image, M, (w, h)).reshape(h, w, -1)


class YOLO26OCR:
    """Detect words with YOLO26-Text and read them with PP-OCRv6.

    Args:
        det_model_path: Converted YOLO26-Text ``.pth``.
        det_config_path: YOLO26-Text YAML config.
        rec_model_path: Converted PP-OCRv6 rec ``.pth``.
        rec_config_path: PP-OCRv6 rec YAML config (default: medium).
        device: Torch device string.
        conf: Detection confidence threshold (0.25 in Ultralytics).
        max_det: Maximum words per image (1000 in Ultralytics OCR).
        imgsz: Detection size (1280 in Ultralytics OCR).
        rec_batch_size: Width-sorted recognition batch size (8).
        det_fuse: Fold detector Conv+BatchNorm before inference (default True).
            ``ultralytics.solutions.OCR`` also fuses (via ``PyTorchBackend``),
            and :meth:`YOLO26Text.fuse` uses the same ``fuse_conv_bn_weights``
            routine, so the default matches the reference weights bit for bit.
            Set to False only to run the unfused Conv+BN graph; the reference
            fuses, so keep True for parity.
        channels_last: NHWC memory format for the detector.  ``None`` (default)
            mirrors Ultralytics' ``AutoBackend``: enabled on x86 CPU when
            MKLDNN is active.  This changes the CPU convolution kernel and the
            last float bits, so leave it on for parity with the reference.
    """

    def __init__(
        self,
        det_model_path,
        det_config_path,
        rec_model_path,
        rec_config_path=None,
        device="cpu",
        conf=0.25,
        iou=0.5,
        max_det=1000,
        imgsz=1280,
        rec_batch_size=8,
        rec_optimize=True,
        end2end=False,
        det_fuse=True,
        channels_last=None,
    ):
        self.detector = YOLO26TextDetector(
            det_model_path,
            det_config_path,
            device=device,
            conf=conf,
            iou=iou,
            max_det=max_det,
            imgsz=imgsz,
            end2end=end2end,
            fuse=det_fuse,
            channels_last=channels_last,
        )
        self.recognizer = PPOCRv6Recognizer(
            rec_model_path, rec_config_path, device=device, batch_size=rec_batch_size, optimize=rec_optimize
        )
        self.conf = self.detector.conf
        self.max_det = self.detector.max_det
        self.imgsz = self.detector.imgsz

    @staticmethod
    def lines(polygons):
        """Group word polygons into lines in reading order.

        Baseline bands are split at horizontal gaps wider than 1.5 text heights.
        """
        bands = []  # [mean center y, max height, indices]
        for i in sorted(range(len(polygons)), key=lambda i: (polygons[i][:, 1].mean(), polygons[i][:, 0].min())):
            y, h = float(polygons[i][:, 1].mean()), float(np.ptp(polygons[i][:, 1]))
            if bands and abs(y - bands[-1][0]) <= max(min(h, bands[-1][1]), 1.0) * 0.5:
                band = bands[-1]
                band[0] = (band[0] * len(band[2]) + y) / (len(band[2]) + 1)
                band[1] = max(band[1], h)
                band[2].append(i)
            else:
                bands.append([y, h, [i]])
        lines = []
        for _, h, indices in sorted(bands, key=lambda band: band[0]):
            indices.sort(key=lambda i: polygons[i][:, 0].min())
            lines.append(indices[:1])
            for i in indices[1:]:
                if polygons[i][:, 0].min() - polygons[lines[-1][-1]][:, 0].max() > 1.5 * h:
                    lines.append([i])
                else:
                    lines[-1].append(i)
        return lines

    def read_words(self, image, polygons, recognize=None):
        """Read word polygons at any page rotation, returning words in reading order."""
        recognize = recognize or self.recognizer
        if not len(polygons):
            return []
        _, _, w, h, angle = xyxyxyxy2xywhr(polygons).T  # w is the long side
        weight = np.where(w >= 2 * h, w - h, 0)
        if (weight * np.cos(2 * angle)).sum() < 0 and weight.sum() <= 0.3 * w.sum():
            weight = weight * (w >= 2 * np.median(h))
        angle = 0.5 * np.arctan2(
            (weight * np.sin(2 * angle)).sum(), (weight * np.cos(2 * angle)).sum()
        )
        turns = []
        for turn in (0, np.pi):
            ih, iw = image.shape[:2]
            rotation = cv2.getRotationMatrix2D((iw / 2, ih / 2), float(np.degrees(angle + turn)), 1.0)
            cos, sin = abs(rotation[0, 0]), abs(rotation[0, 1])
            size = round(ih * sin + iw * cos), round(ih * cos + iw * sin)
            rotation[:, 2] += (size[0] - iw) / 2, (size[1] - ih) / 2
            page = cv2.warpAffine(image, rotation, size, borderValue=(255, 255, 255))
            points = polygons @ rotation[:, :2].T + rotation[:, 2]
            rects = xywhr2xyxyxyxy(xyxyxyxy2xywhr(points))
            turns.append(
                (self.lines(points), [crop_rotated_box(r, page) for r in rects])
            )
        # Read each turn's 8 widest words, keep the more confident turn, reuse its reads.
        widest = [
            sorted((i for i, c in enumerate(crops) if c.size), key=lambda i: crops[i].shape[1])[-8:]
            for _, crops in turns
        ]
        trials = [dict(zip(w, recognize([crops[i] for i in w]))) for w, (_, crops) in zip(widest, turns)]
        best = int(np.argmax([np.mean([0, *(c for _, c in t.values())]) for t in trials]))
        lines, crops = turns[best]
        rest = [i for i, crop in enumerate(crops) if crop.size and i not in trials[best]]
        reads = {**trials[best], **dict(zip(rest, recognize([crops[i] for i in rest])))}
        return [
            {
                "text": reads[i][0],
                "confidence": reads[i][1],
                "detection_index": i,
                "line": k,
                "polygon": polygons[i].tolist(),
            }
            for k, line in enumerate(lines)
            for i in line
            if reads.get(i, ("",))[0]
        ]

    def __call__(self, image, imgsz=None, conf=None, iou=None, max_det=None):
        """Run OCR on a BGR image.

        Returns:
            List of word dictionaries with ``text``, ``confidence`` (recognition),
            ``detection_confidence``, ``detection_index``, ``line`` and
            ``polygon`` (N, 4, 2, original image coordinates).
        """
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        polygons, det_conf, _ = self.detector.detect(
            image, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det
        )
        words = self.read_words(image, polygons, self.recognizer)
        for word in words:
            word["detection_confidence"] = float(det_conf[word["detection_index"]])
        return words
