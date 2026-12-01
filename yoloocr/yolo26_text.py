# SPDX-License-Identifier: AGPL-3.0-only
# Part of the AGPL-3.0 YOLO26-Text OCR component; see yoloocr/LICENSE.
"""Standalone PyTorch inference implementation of Ultralytics YOLO26-Text (OBB).

Note:
    The YOLO26-Text architecture and the Ultralytics inference/post-processing
    logic are licensed under AGPL-3.0.  This file is a re-implementation of that
    inference path; comply with AGPL-3.0 when using or redistributing it.

Only the modules used by the ``yolo26*-text.pt`` checkpoints are implemented:
``Conv``, ``DWConv``, ``Bottleneck``, ``C3k``/``C3k2``, ``C2PSA``/``PSABlock``/
``Attention``, ``SPPF``, ``Concat`` and the YOLO26 oriented-bounding-box head
``OBB26``.  Parameter names are kept identical to Ultralytics so that a
checkpoint ``state_dict`` can be loaded after stripping nothing but the
leading ``model.`` prefix (the converter keeps that prefix, so the mapping is
exact).

References:
    https://github.com/ultralytics/ultralytics (AGPL-3.0)
    https://docs.ultralytics.com/models/yolo26
    https://docs.ultralytics.com/guides/ocr
"""

from __future__ import annotations

import ast
import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_weights


# ---------------------------------------------------------------------------
# Basic layers (mirrors ultralytics.nn.modules)
# ---------------------------------------------------------------------------
def autopad(k, p=None, d=1):
    """Compute padding for ``same`` shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard convolution + batch norm + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class Bottleneck(nn.Module):
    """Standard bottleneck block."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """CSP bottleneck with two convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP bottleneck with three convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n))
        )

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k(C3):
    """C3 with configurable kernel size."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n))
        )


class Attention(nn.Module):
    """Multi-head self-attention used by PSABlock."""

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = ((q * self.scale).transpose(-2, -1) @ k).softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(x)


class PSABlock(nn.Module):
    """Position-sensitive attention block."""

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True):
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """CSP block with stacked PSABlocks."""

    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(
            *(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n))
        )

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C3k2(C2f):
    """C2f variant whose inner blocks are Bottleneck, C3k or Bottleneck+PSABlock."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class SPPF(nn.Module):
    """Spatial pyramid pooling - fast."""

    def __init__(self, c1, c2, k=5, n=3, shortcut=False):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(self.n):
            y.append(self.m(y[-1]))
        y = self.cv2(torch.cat(y, 1))
        return y + x if self.add else y


class Concat(nn.Module):
    """Concatenate a list of tensors along a dimension."""

    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


# ---------------------------------------------------------------------------
# OBB head
# ---------------------------------------------------------------------------
def make_anchors(feats, strides, grid_cell_offset=0.5):
    """Generate anchor points and stride tensors from feature maps."""
    anchor_points, stride_tensor = [], []
    dtype = feats[0].dtype
    for i in range(len(feats)):
        stride = strides[i]
        h, w = feats[i].shape[2:]
        sx = torch.arange(w, dtype=dtype, device=feats[0].device) + grid_cell_offset
        sy = torch.arange(h, dtype=dtype, device=feats[0].device) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(feats[0].new_full((h * w, 1), stride, dtype=dtype))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2rbox(pred_dist, pred_angle, anchor_points, dim=-1):
    """Decode rotated boxes (xywh, angle excluded) from ltrb distances and angles."""
    lt, rb = pred_dist.split(2, dim=dim)
    cos, sin = torch.cos(pred_angle), torch.sin(pred_angle)
    xf, yf = ((rb - lt) / 2).split(1, dim=dim)
    x, y = xf * cos - yf * sin, xf * sin + yf * cos
    xy = torch.cat([x, y], dim=dim) + anchor_points
    return torch.cat([xy, lt + rb], dim=dim)


def _covariance_matrix(boxes):
    gbbs = torch.cat((boxes[:, 2:4].pow(2) / 12, boxes[:, 4:]), dim=-1)
    a, b, c = gbbs.split(1, dim=-1)
    cos2, sin2 = c.cos().pow(2), c.sin().pow(2)
    return a * cos2 + b * sin2, a * sin2 + b * cos2, (a - b) * c.cos() * c.sin()


def batch_probiou(obb1, obb2, eps=1e-7):
    """Probabilistic IoU between all pairs of (N, 5) and (M, 5) rotated boxes."""
    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = (x.squeeze(-1)[None] for x in obb2[..., :2].split(1, dim=-1))
    a1, b1, c1 = _covariance_matrix(obb1)
    a2, b2, c2 = (x.squeeze(-1)[None] for x in _covariance_matrix(obb2))
    t1 = (
        ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2))
        / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)
    ) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)) * 0.5
    t3 = (
        ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2))
        / (4 * ((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0)).sqrt() + eps)
        + eps
    ).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    return 1 - hd


def rotated_nms(boxes, scores, iou_threshold):
    """Fast rotated NMS (Ultralytics ``TorchNMS.fast_nms`` with ``batch_probiou``)."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    sorted_idx = torch.argsort(scores, descending=True)
    boxes = boxes[sorted_idx]
    ious = batch_probiou(boxes, boxes).triu_(diagonal=1)
    pick = torch.nonzero((ious > iou_threshold).sum(0) <= 0).squeeze_(-1)
    return sorted_idx[pick]


def non_max_suppression_obb(prediction, conf_thres=0.25, iou_thres=0.5, max_det=1000, max_nms=30000, max_wh=7680):
    """Rotated NMS for one image of raw (C, N) YOLO26 OBB predictions."""
    nc = prediction.shape[0] - 5
    candidates = prediction[4 : 4 + nc].amax(0) > conf_thres
    x = prediction[:, candidates].transpose(0, 1)
    if not x.shape[0]:
        # [x, y, w, h, conf, cls, angle]
        return torch.zeros((0, 7), dtype=prediction.dtype, device=prediction.device)
    box, cls, angle = x.split((4, nc, 1), 1)
    conf, label = cls.max(1, keepdim=True)
    keep = conf.view(-1) > conf_thres
    x = torch.cat((box, conf, label.float(), angle), 1)[keep]
    if not x.shape[0]:
        return x
    if x.shape[0] > max_nms:
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]
    offset = x[:, 5:6] * max_wh
    rboxes = torch.cat((x[:, :2] + offset, x[:, 2:4], x[:, 6:7]), dim=-1)
    keep = rotated_nms(rboxes, x[:, 4], iou_thres)[:max_det]
    return x[keep]


class OBB26(nn.Module):
    """YOLO26 oriented bounding-box head (end-to-end and one-to-many branches)."""

    def __init__(self, nc=1, ne=1, reg_max=1, end2end=False, ch=(256, 512, 1024)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.ne = ne
        self.no = nc + reg_max * 4
        # Non-persistent buffer so ``.to(device)`` moves the strides too without
        # adding a key to the converted state_dict.
        self.register_buffer("stride", torch.zeros(self.nl), persistent=False)
        self.max_det = 300
        self.agnostic_nms = False
        # Ultralytics keeps the one-to-many (NMS) branch for inference by
        # default even when the checkpoint contains an end-to-end branch.
        self._end2end = False
        c2 = max((16, ch[0] // 4, reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        c4 = max(ch[0] // 4, self.ne)

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * reg_max, 1))
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.cv4 = nn.ModuleList(
            nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1)) for x in ch
        )
        if end2end:
            import copy

            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def end2end(self):
        return getattr(self, "one2one_cv2", None) is not None and self._end2end

    def forward_head(self, x, box_head, cls_head, angle_head=None):
        """Return raw box/score/angle predictions for a head branch."""
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        preds = {"boxes": boxes, "scores": scores, "feats": x}
        if angle_head is not None:
            angle = torch.cat(
                [angle_head[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2
            )
            preds["angle"] = angle
        return preds

    def _decode(self, x):
        shape = x["feats"][0].shape
        anchors, strides = make_anchors(x["feats"], self.stride, 0.5)
        anchors, strides = anchors.transpose(0, 1), strides.transpose(0, 1)
        dbox = dist2rbox(x["boxes"], x["angle"], anchors.unsqueeze(0), dim=1) * strides
        return dbox, x["scores"].sigmoid()

    def _inference(self, x):
        dbox, scores = self._decode(x)
        return torch.cat([dbox, scores, x["angle"]], 1)

    @staticmethod
    def _gather(x, index):
        return x.gather(1, index if x.ndim == 2 else index[..., None].expand(-1, -1, x.shape[-1]))

    def _get_topk_index(self, scores, max_det):
        anchors, nc = scores.shape[1:]
        k = min(max_det, anchors)
        ori_index = scores.max(dim=-1)[0].topk(k, dim=1)[1]
        scores = self._gather(scores, ori_index)
        scores, index = scores.flatten(1).topk(k, dim=1)
        return scores[..., None], (index % nc)[..., None].float(), self._gather(ori_index, index // nc)

    def _postprocess(self, preds):
        boxes, scores, *extra = preds.split(
            [s for s in (4, self.nc, preds.shape[-1] - 4 - self.nc) if s], dim=-1
        )
        scores, conf, idx = self._get_topk_index(scores, self.max_det)
        return torch.cat([self._gather(boxes, idx), scores, conf, *(self._gather(e, idx) for e in extra)], dim=-1)

    def forward(self, x, raw=False):
        """Run the head.

        Args:
            x: List of feature maps (P3, P4, P5).
            raw: When True return the raw one-to-one branch dict instead of decoded predictions.

        Returns:
            In end-to-end mode, ``(B, max_det, 4 + 1 + nc + ne)`` with
            ``[x, y, w, h, conf, cls, angle]``; otherwise the raw
            ``(B, 4 + nc + ne, N)`` predictions.  ``raw=True`` returns the
            branch dictionary for numerical comparison.
        """
        if raw:
            return self.forward_head(x, self.one2one_cv2, self.one2one_cv3, self.one2one_cv4)
        branch = (
            self.forward_head(x, self.one2one_cv2, self.one2one_cv3, self.one2one_cv4)
            if self.end2end
            else self.forward_head(x, self.cv2, self.cv3, self.cv4)
        )
        y = self._inference(branch)
        if self.end2end:
            y = self._postprocess(y.permute(0, 2, 1))
        return y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_divisible(x, divisor=8):
    return math.ceil(x / divisor) * divisor


class YOLO26Text(nn.Module):
    """Inference graph reconstructed from a YOLO26-Text YAML configuration.

    Args:
        cfg: Architecture dictionary with ``nc``, ``end2end``, ``reg_max``,
            ``scales``, ``scale``, ``backbone`` and ``head`` keys, as stored in
            Ultralytics checkpoints.
        ch: Input channels.
    """

    def __init__(self, cfg: dict[str, Any], ch=3):
        super().__init__()
        self.yaml = dict(cfg)
        self.nc = int(cfg.get("nc", 1))
        self.end2end = bool(cfg.get("end2end", False))
        self.reg_max = int(cfg.get("reg_max", 1))
        self.scale = cfg.get("scale")
        scales = cfg.get("scales")
        if scales:
            if self.scale is None:
                if len(scales) != 1:
                    raise ValueError("A 'scale' is required when the config defines multiple scales.")
                self.scale = next(iter(scales))
            depth, width, max_channels = scales[self.scale]
        else:
            depth = width = 1.0
            max_channels = float("inf")

        self.model = nn.ModuleList()
        self.save = []
        ch_list = [ch]
        c2 = ch
        for i, (f, n, m, args) in enumerate(cfg["backbone"] + cfg["head"]):
            args = [self._parse_arg(a) for a in args]
            n = max(round(n * depth), 1) if n > 1 else n
            # Ultralytics resets the channel list after the first layer, so its
            # indices are layer indices (f=-1 is the previous output).
            if i == 0:
                ch_list = [ch]
            c1 = ch_list[f] if isinstance(f, int) else None
            if m == "Conv":
                c2 = make_divisible(min(args[0], max_channels) * width, 8)
                module = Conv(c1, c2, *args[1:])
            elif m == "C3k2":
                c2 = make_divisible(min(args[0], max_channels) * width, 8)
                rest = list(args[1:])
                rest.insert(0, n)  # (n, c3k, e, attn)
                if self.scale in {"m", "l", "x"} and len(rest) > 1:
                    rest[1] = True  # C3k2 uses C3k inner blocks for M/L/X
                module = C3k2(c1, c2, *rest)
            elif m == "SPPF":
                c2 = make_divisible(min(args[0], max_channels) * width, 8)
                module = SPPF(c1, c2, *args[1:])
            elif m == "C2PSA":
                c2 = make_divisible(min(args[0], max_channels) * width, 8)
                module = C2PSA(c1, c2, n, *args[1:])
            elif m == "nn.Upsample":
                c2 = c1
                module = nn.Upsample(*args)
            elif m == "Concat":
                module = Concat(*args)
                c2 = sum(ch_list[x] for x in (f if isinstance(f, list) else [f]))
            elif m == "OBB26":
                nc = self.nc if args[0] == "nc" else int(args[0])
                ne = int(args[1])
                module = OBB26(
                    nc=nc,
                    ne=ne,
                    reg_max=self.reg_max,
                    end2end=self.end2end,
                    ch=tuple(ch_list[x] for x in f),
                )
                c2 = nc + ne
            else:
                raise ValueError(f"Unsupported YOLO26-Text module: {m}")

            module.i = i
            module.f = f
            module.type = m
            self.model.append(module)
            if i == 0:
                ch_list = []
            ch_list.append(c2)
            if isinstance(f, int):
                self.save.append(f)
            else:
                self.save.extend(f)
        self.save = sorted(set(self.save))

        head = self.model[-1]
        # YOLO26 OBB models output P3/8, P4/16 and P5/32.
        head.stride = torch.tensor([8.0, 16.0, 32.0])
        self.stride = head.stride
        # Ultralytics YOLO26 BatchNorm uses eps=1e-3 (not the PyTorch default).
        bn_eps = float(cfg.get("bn_eps", 0.001))
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eps = bn_eps
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _parse_arg(a):
        if isinstance(a, str):
            if a == "nc":
                return "nc"
            if a == "None":
                return None
            try:
                return ast.literal_eval(a)
            except (ValueError, SyntaxError):
                return a
        return a

    def forward(self, x, raw=False):
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x, raw=raw) if isinstance(m, OBB26) else m(x)
            y.append(x)
        return x

    def forward_raw(self, x):
        """Return the raw one-to-one head dictionary (for numerical validation)."""
        return self.forward(x, raw=True)

    @torch.no_grad()
    def fuse(self):
        """Fold every Conv's BatchNorm into the convolution (Ultralytics inference path).

        This calls ``torch.nn.utils.fusion.fuse_conv_bn_weights``, the same
        routine Ultralytics' ``BaseModel.fuse`` uses, so the folded weights are
        bit-identical to the reference.  An algebraically equivalent hand-written
        formula (``w * gamma / sqrt(var + eps)``) rounds differently and left
        the fused weights ~7e-4 away, which is enough to shift detections by
        ~1e-4 px and flip low-confidence OCR words.
        """
        for module in self.modules():
            if isinstance(module, Conv) and isinstance(module.bn, nn.BatchNorm2d):
                bn = module.bn
                module.conv.weight, module.conv.bias = fuse_conv_bn_weights(
                    module.conv.weight,
                    module.conv.bias,
                    bn.running_mean,
                    bn.running_var,
                    bn.eps,
                    bn.weight,
                    bn.bias,
                )
                module.conv.requires_grad_(False)
                module.bn = nn.Identity()
        return self


# ---------------------------------------------------------------------------
# Inference wrapper
# ---------------------------------------------------------------------------
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), scaleup=True, stride=32, auto=True):
    """Letterbox identical to ``ultralytics.data.augment.LetterBox``.

    With ``auto=True`` (the Ultralytics predict default for a single image) only
    the padding needed to reach a stride multiple is added, so the result is not
    necessarily square.
    """
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    new_unpad = max(round(shape[1] * r), 1), max(round(shape[0] * r), 1)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def scale_boxes_xywh(img1_shape, boxes, img0_shape, padding=True):
    """Scale xywh boxes from the letterboxed image to the original image.

    Mirrors ``ultralytics.utils.ops.scale_boxes`` including its rounding.
    """
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    new_h = max(round(img0_shape[0] * gain), 1)
    new_w = max(round(img0_shape[1] * gain), 1)
    gain_y, gain_x = new_h / img0_shape[0], new_w / img0_shape[1]
    pad_x, pad_y = round((img1_shape[1] - new_w) / 2 - 0.1), round((img1_shape[0] - new_h) / 2 - 0.1)
    out = boxes.clone()
    if padding:
        out[..., 0] -= pad_x
        out[..., 1] -= pad_y
    out[..., 0] /= gain_x
    out[..., 1] /= gain_y
    out[..., 2] /= gain_x
    out[..., 3] /= gain_y
    return out


def xywhr2xyxyxyxy(rboxes):
    """Convert (N, 5) ``[cx, cy, w, h, angle]`` boxes to (N, 4, 2) corners.

    Torch inputs stay on-device with the same dtype; NumPy inputs keep their
    dtype (matching ``ultralytics.utils.ops.xywhr2xyxyxyxy``).
    """
    if isinstance(rboxes, torch.Tensor):
        ctr = rboxes[..., :2]
        w, h, angle = (rboxes[..., i : i + 1] for i in range(2, 5))
        cos_value, sin_value = torch.cos(angle), torch.sin(angle)
        vec1 = torch.cat([w / 2 * cos_value, w / 2 * sin_value], -1)
        vec2 = torch.cat([-h / 2 * sin_value, h / 2 * cos_value], -1)
        return torch.stack(
            [ctr + vec1 + vec2, ctr + vec1 - vec2, ctr - vec1 - vec2, ctr - vec1 + vec2], -2
        )
    x = np.asarray(rboxes)
    ctr = x[..., :2]
    w, h, angle = (x[..., i : i + 1] for i in range(2, 5))
    cos_value, sin_value = np.cos(angle), np.sin(angle)
    vec1 = np.concatenate([w / 2 * cos_value, w / 2 * sin_value], -1)
    vec2 = np.concatenate([-h / 2 * sin_value, h / 2 * cos_value], -1)
    return np.stack(
        [ctr + vec1 + vec2, ctr + vec1 - vec2, ctr - vec1 - vec2, ctr - vec1 + vec2], -2
    )


class YOLO26TextDetector:
    """Run a converted YOLO26-Text model on BGR images.

    Args:
        model_path: PyTorch ``state_dict`` produced by
            ``converter/yolo26_text_converter.py``.
        config_path: YAML config containing an ``Architecture`` section.
        device: Torch device string.
        fuse: Fold Conv+BatchNorm before inference (matches Ultralytics).
        end2end: Use the one-to-one head (no NMS).  Ultralytics OCR uses
            ``False`` by default (one-to-many + rotated NMS).
        channels_last: Use NHWC memory format.  ``None`` (default) mirrors
            Ultralytics' ``AutoBackend``: enabled on x86 CPU when MKLDNN is
            active.  The layout changes which CPU convolution kernel runs and
            therefore the last float bits, so matching it is required for
            bit-exact parity with ``ultralytics.solutions.OCR``.
    """

    def __init__(
        self,
        model_path,
        config_path,
        device="cpu",
        conf=0.25,
        iou=0.5,
        max_det=1000,
        imgsz=1280,
        end2end=False,
        fuse=True,
        channels_last=None,
    ):
        import platform
        import sys

        import yaml

        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if "Architecture" in cfg:
            cfg = cfg["Architecture"]
        self.model = YOLO26Text(cfg)
        state = torch.load(model_path, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        if fuse:
            # Ultralytics fuses Conv+BatchNorm before prediction.
            self.model.fuse()
        self.device = torch.device(device)
        self.model.to(self.device)
        if channels_last is None:
            # Ultralytics AutoBackend auto-enables channels_last on x86 CPU.
            channels_last = (
                self.device.type == "cpu"
                and platform.machine() in {"AMD64", "x86_64"}
                and torch.backends.mkldnn.is_available()
                and torch.backends.mkldnn.enabled
                and sys.platform in {"linux", "win32"}
            )
        if channels_last:
            self.model.to(memory_format=torch.channels_last)
        self.channels_last = bool(channels_last)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.imgsz = int(imgsz)
        self.end2end = bool(end2end)
        # Ultralytics' end2end flag selects the one-to-one branch; the default
        # OCR pipeline uses the one-to-many branch with rotated NMS.
        self.model.model[-1]._end2end = self.end2end
        self.names = cfg.get("names", {0: "text"})

    def preprocess(self, img, imgsz):
        padded = letterbox(img, (imgsz, imgsz), scaleup=True)
        x = padded[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
        return torch.from_numpy(x).unsqueeze(0), padded.shape[:2]

    @torch.inference_mode()
    def detect(self, img, imgsz=None, conf=None, iou=None, max_det=None):
        """Detect word polygons.

        Args:
            img: BGR uint8 image.
            imgsz: Inference size; smaller images are never upscaled beyond
                the next multiple of 32 and 1280 as in Ultralytics OCR.
            conf: Confidence threshold.
            iou: Rotated NMS IoU threshold (0.5 when unset in Ultralytics).
            max_det: Maximum number of detections.

        Returns:
            polygons (N, 4, 2) float32 in original image coordinates,
            detection confidences (N,), and the NMS rows (N, 7).
        """
        imgsz = self.imgsz if imgsz is None else int(imgsz)
        conf = self.conf if conf is None else float(conf)
        iou = self.iou if iou is None else float(iou)
        max_det = self.max_det if max_det is None else int(max_det)

        h, w = img.shape[:2]
        size = min(imgsz, -(-max(h, w) // 32) * 32)
        tensor, padded_shape = self.preprocess(img, size)
        tensor = tensor.to(self.device)
        if self.end2end:
            self.model.model[-1].max_det = max(max_det, 300)
            pred = self.model(tensor)[0]
            pred = pred[pred[:, 4] > conf][:max_det]
        else:
            pred = non_max_suppression_obb(self.model(tensor)[0], conf, iou, max_det)
        rboxes = torch.cat([pred[:, :4], pred[:, 6:7]], dim=1)
        boxes = scale_boxes_xywh(padded_shape, rboxes, (h, w))
        polygons = xywhr2xyxyxyxy(boxes)
        pred_cpu = pred.cpu()
        return polygons.cpu().numpy().astype(np.float32), pred_cpu[:, 4].numpy(), pred_cpu.numpy()
