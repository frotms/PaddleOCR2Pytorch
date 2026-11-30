# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""Convert an Ultralytics ``yolo26*-text.pt`` checkpoint to a PytorchOCR state dict.

Only the inference-time model is extracted: the result is a plain
``state_dict`` for :class:`yoloocr.yolo26_text.YOLO26Text`, with parameter names
identical to Ultralytics (``model.<i>...``).  Ultralytics is required for this
conversion step only; inference runs with PyTorch alone.

Example:
    python converter/yolo26_text_converter.py \
        --src_model_path=yolo26x-text.pt \
        --yaml_path=configs/yolo26_text/yolo26x-text.yml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from yoloocr.yolo26_text import YOLO26Text


def load_architecture(yaml_path):
    with open(yaml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "Architecture" in cfg:
        cfg = cfg["Architecture"]
    if cfg.get("scale") is None:
        cfg["scale"] = yaml.safe_load(open(yaml_path, encoding="utf-8"))["Global"].get("scale")
    return cfg


def load_ultralytics_checkpoint(path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "Loading an Ultralytics .pt checkpoint requires the 'ultralytics' package "
            "(pip install ultralytics). It is only needed for conversion."
        ) from exc
    model = ckpt.get("ema") or ckpt.get("model")
    if not hasattr(model, "state_dict"):
        raise SystemExit(f"{path} does not look like an Ultralytics checkpoint.")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_model_path", required=True, help="Ultralytics yolo26*-text.pt checkpoint")
    parser.add_argument("--yaml_path", default=None, help="YAML config (defaults to the checkpoint's embedded architecture)")
    parser.add_argument("--save_path", default=None, help="Output .pth path")
    parser.add_argument("--verify", action="store_true", help="Compare the converted model with the Ultralytics model")
    args = parser.parse_args()

    ultralytics_model = load_ultralytics_checkpoint(args.src_model_path)
    if args.yaml_path:
        cfg = load_architecture(args.yaml_path)
    else:
        cfg = dict(ultralytics_model.yaml)
    cfg.setdefault("scale", getattr(ultralytics_model, "yaml", {}).get("scale"))

    # BatchNorm eps is not stored in a state_dict; carry it over from the
    # checkpoint (YOLO26 checkpoints use 1e-3 instead of PyTorch's 1e-5).
    bn_eps = {m.eps for m in ultralytics_model.modules() if isinstance(m, torch.nn.BatchNorm2d)}
    if len(bn_eps) > 1:
        raise SystemExit(f"mixed BatchNorm eps values found: {sorted(bn_eps)}")
    if bn_eps:
        detected = next(iter(bn_eps))
        if "bn_eps" in cfg and abs(float(cfg["bn_eps"]) - detected) > 1e-12:
            raise SystemExit(
                f"config bn_eps={cfg['bn_eps']} but the checkpoint uses {detected}"
            )
        cfg.setdefault("bn_eps", detected)

    net = YOLO26Text(cfg)
    state = ultralytics_model.state_dict()
    result = net.load_state_dict(state, strict=True)
    print("loaded {} tensors".format(len(state)))
    print("parameters: {:.3f} M".format(sum(p.numel() for p in net.parameters()) / 1e6))

    net.eval()
    with torch.no_grad():
        out = net(torch.zeros(1, 3, 640, 640))
    print("output shape:", tuple(out.shape))

    if args.verify:
        ultralytics_model.float().eval()
        with torch.no_grad():
            ref = ultralytics_model(torch.zeros(1, 3, 640, 640))
        ref = ref[0] if isinstance(ref, tuple) else ref
        diff = (out - ref).abs()
        print("verify vs ultralytics: max={:.3e} mean={:.3e}".format(diff.max().item(), diff.mean().item()))

    save_path = args.save_path or "ptocr_{}.pth".format(
        os.path.splitext(os.path.basename(args.src_model_path))[0]
    )
    torch.save(net.state_dict(), save_path)
    print("model is saved:", save_path)


if __name__ == "__main__":
    main()
