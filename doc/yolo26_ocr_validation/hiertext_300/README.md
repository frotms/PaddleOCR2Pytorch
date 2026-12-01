# HierText 300 图 word-F1 evaluation 记录

本文件记录 YOLO26-Text + PP-OCRv6 的 Ultralytics HierText 基准复现：协议来源、数据准备、
采样、执行命令、指标定义、完整结果和逐图差异。运行时间：2026-11-30 15:07–18:45（CST，CPU）。

## 1. 官方协议

来源：[Ultralytics OCR guide — Benchmarks](https://docs.ultralytics.com/guides/ocr/#benchmarks)
（Ultralytics 8.4.216，RTX PRO 6000，ONNX Runtime 1.32）。

- 数据：HierText validation 的 **300 张照片**，按规则等距采样，长边 480–1600 px；
- 指标：**word F1（百分比）**；
- 归一化：预测词与 GT 词均小写化，只保留字母/数字，长度 ≥ 2；
- 匹配：在每张图内按多重集合匹配，不考虑词的位置；
- 官方 GT 词数：**29,543**；官方 `yolo26x-text` + PP-OCRv6、`imgsz=1280` 的 word F1：**77.4**；
- COCO-Text 在官方方案中仅作为训练数据（Scene Text OBB 数据集），指南没有给出
  COCO-Text 上的官方精度表。

Ultralytics 没有公开这 300 张的固定 `image_id` 列表，因此本复现使用同一采样规则生成
自己的 300 张样本，不能保证与官方逐图相同。

## 2. 数据准备

```bash
mkdir -p hiertext/gt hiertext/source
curl -L -o hiertext/gt/validation.jsonl.gz \
  https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/validation.jsonl.gz
curl -L -o hiertext/source/validation.tgz \
  https://open-images-dataset.s3.amazonaws.com/ocr/validation.tgz
tar -xzf hiertext/source/validation.tgz -C hiertext/source   # 解出 source/validation/<image_id>.jpg
```

目录结构：

```text
hiertext/
  gt/validation.jsonl.gz
  source/validation/<image_id>.jpg
```

数据规模：annotation 1,724 张；长边 480–1600 px 的候选 **1,717** 张。
未提交任何数据集文件。校验和：

| 文件 | SHA-256 |
|---|---|
| `gt/validation.jsonl.gz` | `ce7085d8bf24c2f13df852715c34494e6748cafcabb4bfc7a6e2bb320f58d23a` |
| `source/validation.tgz` | `1903446ab63a9be482b7f279cc54198904987efe2b30d3004225d48d1b84c4bf` |

## 3. 采样

脚本按 `image_id` 排序 annotation，筛选 `480 <= max(width, height) <= 1600`，然后：

```python
indices = np.linspace(0, len(candidates) - 1, 300).round().astype(int)
sample = [candidates[i] for i in indices]
```

本样本统计：

- 图片：**300**（全部可读，无跳过）；GT 词数：ASCII **30,349**，Unicode **30,392**；
- 每图 GT 词数：均值 101.16，最小 0，最大 354；
- 唯一的 0-GT 图 `f4642aa7cacffba4` 两个引擎都没有预测，不影响指标；
- 300 张 `image_id` 与逐图 GT/TP/predicted 见 `summary.json` 的 `per_image`；
- 与官方 29,543 不同（多 806 词），说明两边选取的图片集合不同；因此绝对 F1 不可逐位比较。

## 4. 执行过程

环境：

| 项目 | 值 |
|---|---|
| Python | 3.11.18 |
| torch | 2.15.0+cpu |
| ultralytics（仅 reference） | 8.4.220 |
| onnxruntime（reference） | 1.32.0 |
| CPU | 32 线程，无 GPU |

时间线（CST）：

| 阶段 | 时间 |
|---|---|
| 启动 reference / PyTorch 两个进程（初版移植） | 2026-11-30 15:07 |
| reference 300 张完成 | 2026-11-30 17:26 |
| PyTorch 300 张完成（初版，24 线程） | 2026-11-30 18:39 |
| 首次合并 | 2026-11-30 18:45 |
| **修复后仅重跑 PyTorch 300 张**（8 线程 + channels_last） | **2026-12-01 18:34–20:32** |
| 与同一批 reference 记录合并 | 2026-12-01 20:32 |

初版两个引擎并行：Ultralytics ONNX Runtime 使用 8 线程，PyTorch 使用 24 线程。
修复后的复验只重跑 PyTorch 一侧，并显式使用 `--threads 8` 对齐参考的线程数；
reference 的 300 张逐图记录不变，直接复用。
模型文件（仓库未提交转换后的权重）：

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `yolo26x-text.pt` | 121 MB | `0188cafce4a221539a18232970fce8d668155d7458bd3fc3400c36c2f607d6c6` |
| `ptocr_yolo26x-text.pth` | 240 MB | `5e73ccba2f4dfdabb864a6790e020a53dbdd0e44e64484fbd96230ef6f4986f8` |
| `PP-OCRv6_medium_rec.onnx` | 74 MB | `b5f16087b9521f741b1045b66fa71a5c66af00ccb9c818e5946c7c6a5a4b0fb5` |
| `ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth` | 74 MB | `a6b06d013c5d908f415f499bc0661f238c4c5a0ebb02ccaf4f99bc02847aa780` |

实际执行命令（在仓库根目录运行；`$MODELS` 为模型目录，`$CFG` 为 `configs` 目录）：

```bash
MODELS=/path/to/yolo26ocr_models
CFG=/path/to/PaddleOCR2Pytorch/configs

python tools/validation/hiertext_ocr_benchmark.py \
  --hiertext_root /path/to/hiertext --num_images 300 --imgsz 1280 \
  --engine reference --out bench300_ref \
  --det_pt "$MODELS/yolo26x-text.pt" --det_pth "$MODELS/ptocr_yolo26x-text.pth" \
  --det_cfg "$CFG/yolo26_text/yolo26x-text.yml" \
  --rec_onnx "$MODELS/PP-OCRv6_medium_rec.onnx" \
  --rec_pth "$MODELS/ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth" \
  --rec_cfg "$CFG/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml"

python tools/validation/hiertext_ocr_benchmark.py \
  --hiertext_root /path/to/hiertext --num_images 300 --imgsz 1280 \
  --engine pytorch --out bench300_py --threads 8 \
  --det_pt "$MODELS/yolo26x-text.pt" --det_pth "$MODELS/ptocr_yolo26x-text.pth" \
  --det_cfg "$CFG/yolo26_text/yolo26x-text.yml" \
  --rec_onnx "$MODELS/PP-OCRv6_medium_rec.onnx" \
  --rec_pth "$MODELS/ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth" \
  --rec_cfg "$CFG/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml"

python tools/validation/hiertext_ocr_benchmark.py \
  --hiertext_root /path/to/hiertext --num_images 300 \
  --engine merge --reference_dir bench300_ref --pytorch_dir bench300_py \
  --out bench300_full
```

`--engine merge` 会合并逐图记录并重新计算 summary。`--threads 8` 让 PyTorch 一侧
与 `solutions.OCR` 的 8 线程一致；channels_last 在 x86 CPU 上自动启用。
也可以单进程使用 `--engine both` 顺序运行。

## 5. 指标定义

对每张图：

1. GT：HierText 中 `legible=true` 的词，归一化后长度 ≥ 2；
2. 预测：识别文本归一化后长度 ≥ 2；
3. 用 `Counter` 求多重集合交集，交集大小即该图 TP；
4. 汇总 `TP = Σ TP_i`、`pred = Σ pred_i`、`GT = Σ GT_i`；
5. `precision = TP / pred`，`recall = TP / GT`，
   `word F1 = 2 * precision * recall / (precision + recall) * 100`；
6. “预测词多重集合完全相同”指该图 `Counter(reference) == Counter(pytorch)`。

两种归一化：

- ASCII：`re.sub(r"[^a-z0-9]", "", text.lower())`
- Unicode：保留 `str.isalnum()` 字符

## 6. 结果（修复后）

| 归一化 | 引擎 | GT 词数 | predicted | TP | word F1 |
|---|---|---:|---:|---:|---:|
| ASCII | reference（Ultralytics + ONNX） | 30,349 | 31,235 | 22,904 | **74.3830** |
| ASCII | PyTorch | 30,349 | 31,235 | 22,904 | **74.3830** |
| Unicode | reference | 30,392 | 31,265 | 22,894 | **74.2625** |
| Unicode | PyTorch | 30,392 | 31,265 | 22,894 | **74.2625** |

- **300/300** 张图的预测词多重集合完全相同；
- 没有任何一张图的 TP 或 predicted 不同；
- 两种归一化下，reference 与 PyTorch 的 TP、predicted、word F1 全部相同；
- 逐图指标：`summary.json`（`per_image`）；可读摘要：`summary.md`。

计时：reference 27.72 s/图，PyTorch 23.30 s/图。两者在不同时间、不同进程运行，
期间机器上另有 CPU 密集任务，**不是受控的性能对比**；性能数据见主文档第 9 节
（56 图顺序运行）。PyTorch 本次固定 8 线程以对齐参考的线程数。

## 7. 修复前的差异与根因（历史）

本节保留修复前的差异记录，以及定位根因的实验；修复后的最终结果见 7.5。
修复前：260/300 一致、40 张有差异、6 张 TP/predicted 不同；修复后：300/300 全部一致。

### 7.1 修复前总体

- **260/300** 张图的预测词多重集合完全相同；
- 其余 **40/300** 张不同；ASCII 归一化下 reference-only 词 63 个、PyTorch-only 词 66 个，
  净差为 PyTorch 多 3 个词；
- 差异词数/图分布：

| 差异词数/图 | 图片数 |
|---|---|
| 1 | 2 |
| 2 | 31 |
| 4 | 3 |
| 6 | 1 |
| 10 | 1 |
| 14 | 1 |
| 23 | 1 |

### 7.2 修复前 TP / 预测词数不同的图片

修复前只有 6 张图改变了 TP 或 predicted；总 TP 仍相同：

| image_id | GT | ref TP | ref pred | PyTorch TP | PyTorch pred |
|---|---:|---:|---:|---:|---:|
| `39be71bb738a5618` | 40 | 13 | 41 | 14 | 42 |
| `439f5a9a9178e4e4` | 99 | 73 | 94 | 73 | 95 |
| `7de2f5cff1aee947` | 234 | 24 | 283 | 23 | 282 |
| `a8e61071d4db04b0` | 173 | 113 | 156 | 114 | 156 |
| `b5f5328791706e65` | 191 | 119 | 262 | 118 | 262 |
| `c97ff293a9a809a2` | 161 | 33 | 77 | 33 | 79 |

### 7.3 修复前低置信度抽样

用 `yolo26_ocr_diff.py` 对 4 张代表性差异图做了逐词置信度检查（该脚本的 `text_f1`
是一对一匹配指标，与上面的 word F1 不同，仅用于诊断）：

| image_id | 词数（ref/PyTorch） | det F1 | text F1 | 平均识别置信度（ref/PyTorch） | 差异示例 |
|---|---|---:|---:|---|---|
| `200e91600f19e1af` | 224/224 | 1.000000 | 0.977679 | 0.767 / 0.767 | `NETURRIEN` 0.405 → `NEDURRIEN` 0.411 |
| `39be71bb738a5618` | 47/47 | 1.000000 | 0.957447 | 0.799 / 0.794 | `n` 0.990 → `in` 0.744；`Honepas` 0.882 → `Homepas` 0.884 |
| `7de2f5cff1aee947` | 316/317 | 0.998420 | 0.960506 | 0.544 / 0.543 | 多 1 个检测框；12 vs 11 个归一化词不同 |
| `a8e61071d4db04b0` | 188/188 | 1.000000 | 0.994681 | 0.888 / 0.888 | `70125` 0.770 → `703125` 0.728 |

结论：差异词的识别置信度明显偏低；抽样图的检测 F1 除 `7de2…`（0.998420）外均为 1.0，
行号不一致为 0，没有观察到系统性的检测或阅读顺序偏移。具体根因见 7.4。

### 7.4 根因（实验分析）

差异有两个来源，均已定位并修复；都不是识别器，也不是 NMS/后处理逻辑。

**来源 1（主因）：检测器的内存布局不同。**
Ultralytics 的 `AutoBackend` 在 x86 CPU 上（MKLDNN 可用时）会自动把模型转成
`channels_last`（NHWC）内存格式；本移植最初保持普通 NCHW。权重数值完全相同，
但不同布局走不同的 MKL-DNN 卷积内核，逐层累积后模型输出最大差约 `2.4e-3`。
这个差异传到检测框约 `1e-4 px`；页旋转角是全图检测框的加权统计量，也会随之改变
`1e-9 – 6e-7 rad`，使 `cv2.warpAffine` 采样出的 word crop 相差最多 1 个灰度级。
高置信度词不受影响；置信度 0.4–0.8 的词会翻转字符。

修复：`YOLO26TextDetector` 默认复刻 `AutoBackend` 的自动检测——x86 CPU + MKLDNN
时自动启用 `channels_last`（可用 `channels_last=False` 关闭）。修复后同一输入、
同一线程数下，模型输出与参考逐位相同（最大差 0.0）。

**来源 2（次因）：Conv+BN 融合公式不同。**
参考路径 `ultralytics.solutions.OCR` → `PyTorchBackend.load_model` 会调用
`model.fuse()`，内部使用 `torch.nn.utils.fusion.fuse_conv_bn_weights`。
本实现原来的 `YOLO26Text.fuse()` 是手写等价公式
`w * gamma / sqrt(var + eps)`、`b + (conv_b - mean) * scale`。两者代数等价，但浮点舍入不同，
融合后 conv 权重最大差 **6.9e-4**。

修复：`YOLO26Text.fuse()` 改用 `fuse_conv_bn_weights`。修复后与参考实际执行的模型
（`predictor.model.model`）相比，350 个公共张量（含 166 个 conv 权重、166 个 bias）
**全部逐位相同（最大差 0.0）**。

> 排查时注意：`ref.model.model` 是未被后端使用的原始副本（保留 190 个 BN 层，
> 且不是 channels_last）；参考实际执行的是 `ref.model.predictor.model.model`
> （已融合、channels_last）。对比时必须取后者。

**排除项：**

- **识别器不是来源。** 把两个 pipeline 实际使用的 crop batch 交换喂给两个识别器，
  两边对同一 batch 输出完全相同的文本和置信度。例如 `200e…` idx 130：
  reference batch 两边都读出 `NETURRIEN` (0.405)，PyTorch batch 两边都读出
  `NEDURRIEN` (0.411)。约 `5e-6` 的识别 logits 差异没有造成这些翻转。
- **NMS / 缩放 / 多边形转换不是来源。** 同一份预测分别送入本实现的
  `non_max_suppression_obb` 和 Ultralytics 的 `non_max_suppression(rotated=True)`，
  再各自做 `scale_boxes` + `xywhr2xyxyxyxy`：`39be…` 的 47 个框、
  `a8e…` 的 188 个框全部逐位相同。
- **融合本身不是问题。** 参考也融合 Conv+BN；问题是融合**公式**（来源 2）
  和**内存布局**（来源 1）。

**线程数（运行环境差异）：**
参考 `solutions.OCR` 初始化时把 torch 线程数设为 8。同一份权重在 24 线程下卷积归约
顺序不同，与 8 线程的参考相比模型输出还可差约 `2.6e-4`。因此做逐位对比时应显式
指定 `--threads 8`；日常使用可以放开线程数换取速度，结果只会在末位略有差别。

### 7.5 修复后复验

- 单张复验：`39be71bb738a5618`（修复前 `n`/`in`、`Honepas`/`Homepas` 差异）
  在 `--threads 8`、channels_last、修正融合下：
  `words 47/47, det_f1=1.000000, text_f1=1.000000, char_sim=1.000000`。
- 全量 300 张（只重跑 PyTorch 一侧，复用同一批 reference 逐图记录）：
  - ASCII：双方 TP 22,904 / predicted 31,235 / word F1 **74.3830**；
  - Unicode：双方 TP 22,894 / predicted 31,265 / word F1 **74.2625**；
  - 逐词多重集合一致：**300/300**；TP/predicted 不同的图片：**0**；
  - PyTorch 侧 23.30 s/图（8 线程，含机器上其它任务的 CPU 争用）。

## 8. 与官方 77.4 的差异

- 官方 300 张列表未公开；本采样 GT 为 30,349 词，官方为 29,543 词，图片集合不同；
- 官方在 RTX PRO 6000 + Ultralytics 8.4.216 / ONNX Runtime 1.32 上测量，本记录为 CPU；
- 因此本记录的 reference F1 74.3830 **不是**官方 77.4 的直接复现，也不能逐位对齐；
- 本复现的验收目标是：同一批图片上 reference 与 PyTorch 的 word F1 一致——修复后
  **300/300 张逐词完全相同**，TP、predicted、F1 完全相同；
- COCO-Text 只作为官方训练数据，官方没有给出 COCO-Text 精度表，因此没有跑 COCO-Text
  评测，也没有可对齐的官方数字。

## 9. 限制

- 只有 CPU 结果；GPU 路径未做实机 benchmark；
- reference 与 PyTorch 在不同时间运行，耗时含机器上其它任务的 CPU 争用，不作为性能结论；
- 逐词置信度只抽样了 4 张图，benchmark 本身不保存每个词的置信度；
- 原始 OCR 输出未提交；仓库保留逐图指标（`summary.json`）；
- 采样是确定性的，但不是官方列表；换用 `--num_images`/`--limit` 会得到不同样本。

## 10. 文件与复现

| 文件 | 内容 |
|---|---|
| `summary.md` | 可读结果摘要 |
| `summary.json` | 协议、环境、汇总指标、300 张逐图 TP/pred/耗时 |
| `../../tools/validation/hiertext_ocr_benchmark.py` | 复现脚本 |
| `../README.md` | 数据准备、命令和 56 图差分验证 |

复现命令见第 4 节；数据和模型校验和见第 2、4 节。
