# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""Differential validation: PyTorch YOLO26-Text + PP-OCRv6 vs Ultralytics OCR.

Runs the original Ultralytics solution (YOLO26-Text ``.pt`` + PP-OCRv6
``.onnx`` on ONNX Runtime) and this repository's pure PyTorch pipeline on the
same images, then reports detection/text agreement.

The validation environment needs ``ultralytics``, ``onnxruntime`` and
``shapely`` in addition to this repository's runtime dependencies.

Example:
    python tools/validation/yolo26_ocr_diff.py \
        --images /path/to/images \
        --det_pt yolo26x-text.pt \
        --det_pth ptocr_yolo26x-text.pth \
        --det_cfg configs/yolo26_text/yolo26x-text.yml \
        --rec_onnx PP-OCRv6_medium_rec.onnx \
        --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
        --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
        --out validation/yolo26x-text
"""

import argparse
import difflib
import json
import os
import sys
import time

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(__dir__, "../..")))

import cv2
import numpy as np
import torch

from yoloocr import YOLO26OCR

_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def image_list(path):
    if os.path.isfile(path):
        return [path]
    return sorted(
        os.path.join(path, f) for f in os.listdir(path) if os.path.splitext(f)[1].lower() in _IMAGE_EXT
    )


def polygon_iou(a, b):
    from shapely.geometry import Polygon

    pa, pb = Polygon(np.asarray(a).reshape(-1, 2)), Polygon(np.asarray(b).reshape(-1, 2))
    if not pa.is_valid:
        pa = pa.buffer(0)
    if not pb.is_valid:
        pb = pb.buffer(0)
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter + 1e-9)


def match_words(ours, ref, iou_threshold=0.5):
    """Greedy one-to-one polygon matching, highest IoU first."""
    pairs = []
    for i, a in enumerate(ours):
        for j, b in enumerate(ref):
            value = polygon_iou(a["polygon"], b["polygon"])
            if value >= iou_threshold:
                pairs.append((value, i, j))
    pairs.sort(reverse=True)
    used_i, used_j, matches = set(), set(), []
    for value, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            matches.append((value, i, j))
    return matches


def compare(ours, ref):
    matches = match_words(ours, ref)
    tp_det = len(matches)
    tp_text = sum(1 for _, i, j in matches if ours[i]["text"] == ref[j]["text"])
    n_o, n_r = len(ours), len(ref)

    def f1(tp, n1, n2):
        p = tp / n1 if n1 else (1.0 if n2 == 0 else 0.0)
        r = tp / n2 if n2 else 1.0
        return p, r, 2 * p * r / (p + r) if p + r else 1.0

    det_p, det_r, det_f1 = f1(tp_det, n_o, n_r)
    text_p, text_r, text_f1 = f1(tp_text, n_o, n_r)
    char_sims = [
        difflib.SequenceMatcher(None, ours[i]["text"], ref[j]["text"]).ratio() for _, i, j in matches
    ]
    conf_maes = [abs(ours[i]["confidence"] - ref[j]["confidence"]) for _, i, j in matches]
    det_conf_maes = [
        abs(ours[i]["detection_confidence"] - ref[j]["detection_confidence"]) for _, i, j in matches
    ]
    line_mismatch = sum(1 for _, i, j in matches if ours[i]["line"] != ref[j]["line"])
    return {
        "count_ours": n_o,
        "count_ref": n_r,
        "matched_detections": tp_det,
        "matched_texts": tp_text,
        "det_precision": det_p,
        "det_recall": det_r,
        "det_f1": det_f1,
        "text_precision": text_p,
        "text_recall": text_r,
        "text_f1": text_f1,
        "char_similarity": float(np.mean(char_sims)) if char_sims else 1.0,
        "rec_conf_mae": float(np.mean(conf_maes)) if conf_maes else 0.0,
        "det_conf_mae": float(np.mean(det_conf_maes)) if det_conf_maes else 0.0,
        "line_mismatch": line_mismatch,
        "polygon_iou_min": float(min((m[0] for m in matches), default=1.0)),
        "polygon_iou_mean": float(np.mean([m[0] for m in matches])) if matches else 1.0,
    }


def build_ours(args):
    return YOLO26OCR(
        args.det_pth,
        args.det_cfg,
        args.rec_pth,
        args.rec_cfg,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        imgsz=args.imgsz,
        rec_batch_size=args.rec_batch_size,
        det_fuse=args.det_fuse,
        channels_last=args.channels_last,
    )


def build_reference(args):
    from ultralytics import solutions

    recognizer = args.rec_onnx[:-5] if args.rec_onnx.endswith(".onnx") else args.rec_onnx
    return solutions.OCR(
        model=args.det_pt,
        recognizer=recognizer,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        imgsz=args.imgsz,
        verbose=False,
    )


def model_level_check(args, images):
    """Compare raw detector outputs and PP-OCRv6 logits against the reference."""
    from yoloocr import PPOCRv6Recognizer, YOLO26TextDetector

    # Use unfused/unoptimised NCHW modules so this isolates conversion numerics
    # from Ultralytics' Conv+BN fusion, channels_last layout and TorchScript.
    det = YOLO26TextDetector(
        args.det_pth, args.det_cfg, device=args.device, fuse=False, channels_last=False
    )
    ckpt = torch.load(args.det_pt, map_location="cpu", weights_only=False)
    ref_model = (ckpt.get("ema") or ckpt.get("model")).float().eval()
    detector = {"images": [], "max_abs_diff": 0.0}
    for path in images:
        image = cv2.imread(path)
        h, w = image.shape[:2]
        size = min(args.imgsz, -(-max(h, w) // 32) * 32)
        tensor, _ = det.preprocess(image, size)
        with torch.inference_mode():
            ours = det.model(tensor)[0]
            ref = ref_model(tensor)
        ref = ref[0] if isinstance(ref, (tuple, list)) else ref
        if ref.ndim == ours.ndim + 1:
            ref = ref[0]
        diff = float((ours - ref).abs().max())
        detector["images"].append({"image": os.path.basename(path), "max_abs_diff": diff})
        detector["max_abs_diff"] = max(detector["max_abs_diff"], diff)

    # PP-OCRv6: random inputs of two widths, PyTorch vs ONNX Runtime.
    recognizer = PPOCRv6Recognizer(args.rec_pth, args.rec_cfg, device=args.device, optimize=False)
    import onnxruntime as ort

    session = ort.InferenceSession(args.rec_onnx, providers=["CPUExecutionProvider"])
    rec = {"widths": [], "max_abs_diff": 0.0}
    rng = np.random.default_rng(666)
    for width in (320, 800):
        x = rng.standard_normal((1, 3, 48, width)).astype(np.float32)
        onnx_out = session.run(None, {"x": x})[0]
        with torch.inference_mode():
            torch_out = recognizer.net(torch.from_numpy(x)).numpy()
        diff = float(np.abs(torch_out - onnx_out).max())
        rec["widths"].append({"width": width, "max_abs_diff": diff})
        rec["max_abs_diff"] = max(rec["max_abs_diff"], diff)
    return {"detector": detector, "recognizer": rec}


def summarize(rows):
    total_o = sum(r["count_ours"] for r in rows)
    total_r = sum(r["count_ref"] for r in rows)
    matched = sum(r["matched_detections"] for r in rows)
    matched_text = sum(r["matched_texts"] for r in rows)

    def f1(tp, n1, n2):
        p = tp / n1 if n1 else 1.0
        r = tp / n2 if n2 else 1.0
        return p, r, 2 * p * r / (p + r) if p + r else 1.0

    det_p, det_r, det_f1 = f1(matched, total_o, total_r)
    text_p, text_r, text_f1 = f1(matched_text, total_o, total_r)
    return {
        "images": len(rows),
        "words_ours": total_o,
        "words_ref": total_r,
        "detection_precision": det_p,
        "detection_recall": det_r,
        "detection_f1": det_f1,
        "text_precision": text_p,
        "text_recall": text_r,
        "text_f1": text_f1,
        "char_similarity_mean": float(np.mean([r["char_similarity"] for r in rows])),
        "rec_conf_mae_mean": float(np.mean([r["rec_conf_mae"] for r in rows])),
        "det_conf_mae_mean": float(np.mean([r["det_conf_mae"] for r in rows])),
        "line_mismatch_total": sum(r["line_mismatch"] for r in rows),
        "images_all_text_exact": sum(1 for r in rows if r["text_f1"] >= 1.0),
        "polygon_iou_mean": float(np.mean([r["polygon_iou_mean"] for r in rows])),
        "polygon_iou_min": float(min(r["polygon_iou_min"] for r in rows)),
        "ours_seconds_mean": float(np.mean([r["ours_seconds"] for r in rows])),
        "ref_seconds_mean": float(np.mean([r["ref_seconds"] for r in rows])),
    }


def write_markdown(summary, model_level, out_dir, args):
    lines = ["# YOLO26-Text + PP-OCRv6 differential validation", ""]
    lines.append("- Detector: `{}` -> `{}`".format(os.path.basename(args.det_pt), os.path.basename(args.det_pth)))
    lines.append("- Recognizer: ONNX Runtime `{}` -> PyTorch `{}`".format(
        os.path.basename(args.rec_onnx), os.path.basename(args.rec_pth)))
    lines.append("- Settings: imgsz={}, conf={}, iou={}, max_det={}".format(
        args.imgsz, args.conf, args.iou, args.max_det))
    lines.append("")
    if model_level:
        lines.append("## Model-level numerical agreement")
        lines.append("")
        lines.append("- Detector raw output max abs diff: {:.3e}".format(model_level["detector"]["max_abs_diff"]))
        lines.append("- PP-OCRv6 logits max abs diff: {:.3e}".format(model_level["recognizer"]["max_abs_diff"]))
        lines.append("")
    lines.append("## End-to-end pipeline")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    for key, value in summary.items():
        if isinstance(value, float):
            value = "{:.6f}".format(value)
        lines.append("| {} | {} |".format(key, value))
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="Image file or directory")
    parser.add_argument("--det_pt", required=True, help="Ultralytics yolo26*-text.pt")
    parser.add_argument("--det_pth", required=True, help="Converted YOLO26-Text .pth")
    parser.add_argument("--det_cfg", required=True, help="YOLO26-Text YAML")
    parser.add_argument("--rec_onnx", required=True, help="PP-OCRv6 .onnx used by Ultralytics")
    parser.add_argument("--rec_pth", required=True, help="Converted PP-OCRv6 rec .pth")
    parser.add_argument("--rec_cfg", required=True, help="PP-OCRv6 rec YAML")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max_det", type=int, default=1000)
    parser.add_argument("--rec_batch_size", type=int, default=8)
    parser.add_argument(
        "--det_fuse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fold detector Conv+BN (default); the reference does the same",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="torch CPU threads; set 8 to match the reference (solutions.OCR sets 8)",
    )
    parser.add_argument(
        "--channels_last",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="NHWC detector memory format (default: auto, matching Ultralytics on x86 CPU)",
    )
    parser.add_argument("--skip_model_check", action="store_true")
    args = parser.parse_args()

    if args.threads is not None:
        import torch

        torch.set_num_threads(int(args.threads))

    paths = image_list(args.images)
    if not paths:
        raise SystemExit("no images found in " + args.images)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "reference"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "pytorch"), exist_ok=True)

    print("building PyTorch pipeline ...", flush=True)
    ours = build_ours(args)
    print("building Ultralytics reference ...", flush=True)
    reference = build_reference(args)

    model_level = None
    if not args.skip_model_check:
        print("running model-level numerical check ...", flush=True)
        model_level = model_level_check(args, paths[:3])
        print(json.dumps(model_level, indent=1), flush=True)

    rows = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print("skip unreadable image:", path, flush=True)
            continue
        name = os.path.basename(path)
        t = time.time()
        our_words = ours(image)
        ours_seconds = time.time() - t
        t = time.time()
        ref_words = reference(image).texts
        ref_seconds = time.time() - t
        metrics = compare(our_words, ref_words)
        metrics.update({"image": name, "shape": list(image.shape[:2]),
                        "ours_seconds": ours_seconds, "ref_seconds": ref_seconds})
        rows.append(metrics)
        print(
            "{}: words {}/{}  det_f1={:.6f}  text_f1={:.6f}  char_sim={:.6f}  line_mismatch={}".format(
                name, len(our_words), len(ref_words), metrics["det_f1"], metrics["text_f1"],
                metrics["char_similarity"], metrics["line_mismatch"],
            ),
            flush=True,
        )
        with open(os.path.join(args.out, "pytorch", os.path.splitext(name)[0] + ".json"), "w", encoding="utf-8") as f:
            json.dump(our_words, f, ensure_ascii=False, indent=1)
        with open(os.path.join(args.out, "reference", os.path.splitext(name)[0] + ".json"), "w", encoding="utf-8") as f:
            json.dump(ref_words, f, ensure_ascii=False, indent=1)

    summary = summarize(rows)
    result = {"summary": summary, "model_level": model_level, "per_image": rows}
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    write_markdown(summary, model_level, args.out, args)
    print(json.dumps(summary, indent=1), flush=True)
    print("results written to", args.out, flush=True)


if __name__ == "__main__":
    main()
