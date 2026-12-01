# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""HierText word-F1 benchmark for the YOLO26-Text + PP-OCRv6 OCR pipeline.

Implements the protocol documented by Ultralytics for the YOLO OCR guide:
300 photos sampled evenly from the HierText validation split (long side
480-1600 px); predicted and ground-truth words are lowercased, reduced to
letters and digits, kept when at least two characters long, and matched within
each image regardless of position (multiset matching).  Word F1 is reported in
percent.

The exact 300-photo list used by Ultralytics is not published; this script uses
a deterministic even sample and records its ground-truth word count.

Engines can run independently so the reference and PyTorch runs can execute in
parallel, then be combined:

    python tools/validation/hiertext_ocr_benchmark.py --engine reference ...
    python tools/validation/hiertext_ocr_benchmark.py --engine pytorch ...
    python tools/validation/hiertext_ocr_benchmark.py --engine combine ...

or sequentially with ``--engine both``.
"""

import argparse
import gzip
import json
import os
import re
import sys
import time
from collections import Counter

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(__dir__, "../..")))

import cv2
import numpy as np


def normalize_ascii(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def normalize_unicode(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def load_annotations(root, split="validation"):
    path = os.path.join(root, "gt", f"{split}.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        annotations = json.load(f)["annotations"]
    return sorted(annotations, key=lambda a: a["image_id"])


def sample_annotations(annotations, num_images, min_side=480, max_side=1600):
    candidates = [
        a for a in annotations if min_side <= max(a["image_width"], a["image_height"]) <= max_side
    ]
    if len(candidates) < num_images:
        raise ValueError(f"only {len(candidates)} images in the requested size range")
    indices = np.linspace(0, len(candidates) - 1, num_images).round().astype(int)
    return [candidates[i] for i in indices]


def ground_truth_words(annotation, normalizer):
    words = []
    for paragraph in annotation["paragraphs"]:
        for line in paragraph["lines"]:
            for word in line["words"]:
                if word["legible"]:
                    text = normalizer(word["text"])
                    if len(text) >= 2:
                        words.append(text)
    return words


def predicted_words(words, normalizer):
    result = []
    for word in words:
        text = normalizer(word["text"])
        if len(text) >= 2:
            result.append(text)
    return result


def count_tp(pred, gt):
    return sum((Counter(pred) & Counter(gt)).values())


def summarize(records, normalizer_name):
    gt_total = sum(r["gt_count"] for r in records)
    ref_tp = sum(r["reference_tp"] for r in records)
    ref_pred = sum(r["reference_pred"] for r in records)
    our_tp = sum(r["pytorch_tp"] for r in records)
    our_pred = sum(r["pytorch_pred"] for r in records)

    def f1(tp, pred, gt):
        precision = tp / pred if pred else 0.0
        recall = tp / gt if gt else 0.0
        return 100 * 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "normalizer": normalizer_name,
        "images": len(records),
        "gt_words": gt_total,
        "reference": {"tp": ref_tp, "pred": ref_pred, "f1": f1(ref_tp, ref_pred, gt_total)},
        "pytorch": {"tp": our_tp, "pred": our_pred, "f1": f1(our_tp, our_pred, gt_total)},
        "identical_word_multisets": sum(
            1 for r in records if Counter(r["reference_words"]) == Counter(r["pytorch_words"])
        ),
        "reference_seconds_mean": float(np.mean([r["reference_seconds"] for r in records])),
        "pytorch_seconds_mean": float(np.mean([r["pytorch_seconds"] for r in records])),
    }


def make_engines(args):
    engines = {}
    if args.engine in {"reference", "both"}:
        from ultralytics import solutions

        recognizer = args.rec_onnx[:-5] if args.rec_onnx.endswith(".onnx") else args.rec_onnx
        engines["reference"] = solutions.OCR(
            model=args.det_pt,
            recognizer=recognizer,
            device=args.device,
            imgsz=args.imgsz,
            verbose=False,
        )
    if args.engine in {"pytorch", "both"}:
        from yoloocr import YOLO26OCR

        engines["pytorch"] = YOLO26OCR(
            args.det_pth,
            args.det_cfg,
            args.rec_pth,
            args.rec_cfg,
            device=args.device,
            imgsz=args.imgsz,
            det_fuse=args.det_fuse,
            channels_last=args.channels_last,
        )
    return engines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hiertext_root", required=True, help="Directory with gt/ and source/validation/")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--num_images", type=int, default=300)
    parser.add_argument("--min_side", type=int, default=480)
    parser.add_argument("--max_side", type=int, default=1600)
    parser.add_argument("--engine", choices=["both", "reference", "pytorch", "combine", "merge"], default="both")
    parser.add_argument("--out", required=True)
    parser.add_argument("--reference_dir", help="Per-image JSON dir for --engine merge")
    parser.add_argument("--pytorch_dir", help="Per-image JSON dir for --engine merge")
    parser.add_argument("--det_pt", help="Ultralytics yolo26*-text.pt (reference)")
    parser.add_argument("--det_pth", help="Converted YOLO26-Text .pth")
    parser.add_argument("--det_cfg", help="YOLO26-Text YAML")
    parser.add_argument("--rec_onnx", help="PP-OCRv6 .onnx (reference)")
    parser.add_argument("--rec_pth", help="Converted PP-OCRv6 rec .pth")
    parser.add_argument("--rec_cfg", help="PP-OCRv6 rec YAML")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=1280)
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
    parser.add_argument("--limit", type=int, default=None, help="Debug: only the first N sampled images")
    args = parser.parse_args()

    if args.threads is not None:
        import torch

        torch.set_num_threads(int(args.threads))

    os.makedirs(args.out, exist_ok=True)
    annotations = load_annotations(args.hiertext_root, args.split)
    sample = sample_annotations(annotations, args.num_images, args.min_side, args.max_side)
    if args.limit:
        sample = sample[: args.limit]

    if args.engine == "combine":
        return combine(args, sample)
    if args.engine == "merge":
        merge_dirs(args, sample)
        return combine(args, sample)

    normalizers = {"ascii": normalize_ascii, "unicode": normalize_unicode}
    engines = make_engines(args)
    records = {}
    for index, annotation in enumerate(sample):
        image_id = annotation["image_id"]
        image_path = os.path.join(args.hiertext_root, "source", args.split, f"{image_id}.jpg")
        image = cv2.imread(image_path)
        if image is None:
            print("skip unreadable:", image_path, flush=True)
            continue
        record = {"image_id": image_id, "shape": list(image.shape[:2])}
        for name in ("reference", "pytorch"):
            if name not in engines:
                continue
            start = time.time()
            words = engines[name](image)
            if name == "reference":
                words = words.texts
            record[f"{name}_seconds"] = time.time() - start
            record[f"{name}_words"] = [w["text"] for w in words]
        record["gt_words"] = ground_truth_words(annotation, normalize_ascii)
        records[image_id] = record
        with open(os.path.join(args.out, f"{image_id}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        print(f"[{index + 1}/{len(sample)}] {image_id} gt={len(record['gt_words'])}", flush=True)

    build_summary(args, sample, records)
    return 0


def load_records(args, sample):
    records = {}
    for annotation in sample:
        image_id = annotation["image_id"]
        path = os.path.join(args.out, f"{image_id}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                records[image_id] = json.load(f)
    return records


def merge_dirs(args, sample):
    """Merge independently produced reference/pytorch per-image records."""
    if not args.reference_dir or not args.pytorch_dir:
        raise SystemExit("--engine merge requires --reference_dir and --pytorch_dir")
    for annotation in sample:
        image_id = annotation["image_id"]
        merged = {}
        for directory in (args.reference_dir, args.pytorch_dir):
            path = os.path.join(directory, f"{image_id}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    merged.update(json.load(f))
        if merged:
            with open(os.path.join(args.out, f"{image_id}.json"), "w", encoding="utf-8") as f:
                json.dump(merged, f, ensure_ascii=False)


def combine(args, sample):
    records = load_records(args, sample)
    build_summary(args, sample, records)
    return 0


def build_summary(args, sample, records):
    normalizers = {"ascii": normalize_ascii, "unicode": normalize_unicode}
    rows_by_normalizer = {}
    for normalizer_name, normalizer in normalizers.items():
        rows = []
        for annotation in sample:
            image_id = annotation["image_id"]
            record = records.get(image_id)
            if record is None:
                continue
            row = {
                "image_id": image_id,
                "gt_count": 0,
                "reference_tp": 0,
                "reference_pred": 0,
                "pytorch_tp": 0,
                "pytorch_pred": 0,
                "reference_words": [],
                "pytorch_words": [],
                "reference_seconds": record.get("reference_seconds", 0.0),
                "pytorch_seconds": record.get("pytorch_seconds", 0.0),
            }
            gt = ground_truth_words(annotation, normalizer)
            row["gt_count"] = len(gt)
            for name in ("reference", "pytorch"):
                if f"{name}_words" not in record:
                    continue
                pred = predicted_words([{"text": t} for t in record[f"{name}_words"]], normalizer)
                row[f"{name}_words"] = pred
                row[f"{name}_pred"] = len(pred)
                row[f"{name}_tp"] = count_tp(pred, gt)
            rows.append(row)
        rows_by_normalizer[normalizer_name] = rows

    summary = {
        "protocol": {
            "dataset": "HierText validation",
            "sample": "evenly spaced by image_id, long side 480-1600 px",
            "num_images": len(sample),
            "normalization": "lowercase, keep letters/digits, length >= 2, multiset match within image",
            "imgsz": args.imgsz,
        },
        "ascii": summarize(rows_by_normalizer["ascii"], "ascii"),
        "unicode": summarize(rows_by_normalizer["unicode"], "unicode"),
        "per_image": rows_by_normalizer["ascii"],
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    lines = [
        "# HierText OCR word-F1 benchmark",
        "",
        "- Images: {} (evenly spaced, long side {}-{} px)".format(
            len(rows), args.min_side, args.max_side
        ),
        "- Settings: imgsz={}, word-level multiset matching within each image".format(args.imgsz),
        "- Reference: Ultralytics YOLO26-Text + PP-OCRv6 ONNX Runtime",
        "- PyTorch: yoloocr.YOLO26OCR",
        "",
        "| normalizer | engine | GT words | predicted | TP | word F1 |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("ascii", "unicode"):
        lines.append(
            "| {} | reference | {} | {} | {} | {:.4f} |".format(
                key, summary[key]["gt_words"], summary[key]["reference"]["pred"],
                summary[key]["reference"]["tp"], summary[key]["reference"]["f1"],
            )
        )
        lines.append(
            "| {} | PyTorch | {} | {} | {} | {:.4f} |".format(
                key, summary[key]["gt_words"], summary[key]["pytorch"]["pred"],
                summary[key]["pytorch"]["tp"], summary[key]["pytorch"]["f1"],
            )
        )
    lines += [
        "",
        "- Identical predicted-word multisets: {}/{}".format(
            summary["ascii"]["identical_word_multisets"], len(rows)
        ),
        "- Mean time: reference {:.2f}s, PyTorch {:.2f}s".format(
            summary["ascii"]["reference_seconds_mean"], summary["ascii"]["pytorch_seconds_mean"]
        ),
    ]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
