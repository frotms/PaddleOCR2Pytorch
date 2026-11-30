# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""OCR with a pure PyTorch YOLO26-Text + PP-OCRv6 pipeline.

Example:
    python tools/infer/predict_yolo26_ocr.py \
        --image_dir=doc/imgs_en \
        --det_model_path=ptocr_yolo26x-text.pth \
        --rec_model_path=ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
        --save_json=output/yolo26_ocr --save_img=output/yolo26_ocr
"""

import argparse
import json
import os
import sys

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(__dir__, "../..")))

import cv2
import numpy as np

from yoloocr import YOLO26OCR

_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def get_image_list(path):
    if os.path.isfile(path):
        return [path]
    return sorted(
        os.path.join(path, f) for f in os.listdir(path) if os.path.splitext(f)[1].lower() in _IMAGE_EXT
    )


def draw_result(image, words, font_path=None):
    """Draw word polygons and recognised text on a copy of ``image``."""
    canvas = image.copy()
    for word in words:
        polygon = np.asarray(word["polygon"], dtype=np.int32)
        cv2.polylines(canvas, [polygon], True, (0, 255, 0), 2)
    try:
        from PIL import Image, ImageDraw, ImageFont

        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        font = ImageFont.truetype(font_path, 16) if font_path and os.path.exists(font_path) else ImageFont.load_default()
        for word in words:
            x, y = np.asarray(word["polygon"]).reshape(-1, 2).min(0)
            draw.text((int(x), max(0, int(y) - 18)), word["text"], fill=(0, 0, 255), font=font)
        canvas = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        for word in words:
            x, y = np.asarray(word["polygon"]).reshape(-1, 2).min(0)
            cv2.putText(canvas, word["text"], (int(x), max(12, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True, help="Image file or directory")
    parser.add_argument("--det_model_path", required=True, help="Converted YOLO26-Text .pth")
    parser.add_argument(
        "--det_config_path",
        default=os.path.join(__dir__, "../../configs/yolo26_text/yolo26x-text.yml"),
        help="YOLO26-Text YAML config",
    )
    parser.add_argument("--rec_model_path", required=True, help="Converted PP-OCRv6 rec .pth")
    parser.add_argument(
        "--rec_config_path",
        default=os.path.join(__dir__, "../../configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml"),
        help="PP-OCRv6 rec YAML config",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5, help="Rotated NMS IoU")
    parser.add_argument("--max_det", type=int, default=1000)
    parser.add_argument("--rec_batch_size", type=int, default=8)
    parser.add_argument("--no_optimize", action="store_true", help="Disable TorchScript recognition optimisation")
    parser.add_argument("--save_json", default=None, help="Directory for per-image JSON results")
    parser.add_argument("--save_img", default=None, help="Directory for annotated images")
    parser.add_argument("--font_path", default=os.path.join(__dir__, "../../doc/fonts/simfang.ttf"))
    args = parser.parse_args()

    ocr = YOLO26OCR(
        args.det_model_path,
        args.det_config_path,
        args.rec_model_path,
        args.rec_config_path,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        imgsz=args.imgsz,
        rec_batch_size=args.rec_batch_size,
        rec_optimize=not args.no_optimize,
    )

    for path in get_image_list(args.image_dir):
        image = cv2.imread(path)
        if image is None:
            print("skip unreadable image:", path)
            continue
        words = ocr(image)
        print("\n{}: {} words".format(path, len(words)))
        for word in words:
            print("line {:>2}  {:>6.3f}  {:>6.3f}  {}".format(
                word["line"], word["confidence"], word["detection_confidence"], word["text"]
            ))
        if args.save_json:
            os.makedirs(args.save_json, exist_ok=True)
            out = os.path.join(args.save_json, os.path.splitext(os.path.basename(path))[0] + ".json")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(words, f, ensure_ascii=False, indent=1)
        if args.save_img:
            os.makedirs(args.save_img, exist_ok=True)
            out = os.path.join(args.save_img, os.path.basename(path))
            cv2.imwrite(out, draw_result(image, words, args.font_path))


if __name__ == "__main__":
    main()
