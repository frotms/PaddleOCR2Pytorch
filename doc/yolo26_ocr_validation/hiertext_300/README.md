# HierText 300 图 word-F1 evaluation 记录

本文件记录 YOLO26-Text + PP-OCRv6 的 Ultralytics HierText 基准复现：协议来源、数据准备、
采样、执行命令、指标定义、完整结果和逐图结果。PyTorch 复验运行时间：
2026-12-01 18:34–20:32（CST，CPU）；reference 逐图记录于 2026-11-30 生成并复用。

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
| CPU | 主机 32 线程；本次 PyTorch 使用 8 线程，无 GPU |

时间线（CST）：

| 阶段 | 时间 |
|---|---|
| reference 300 张完成（`--engine reference`） | 2026-11-30 17:26 |
| PyTorch 300 张复验（`--engine pytorch --threads 8`） | 2026-12-01 18:34–20:32 |
| 与同一批 reference 记录合并 | 2026-12-01 20:32 |

PyTorch 侧显式使用 `--threads 8` 对齐 `solutions.OCR` 的线程数；channels_last
在 x86 CPU 上自动启用。reference 的 300 张逐图记录直接复用。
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

## 6. 结果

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

## 7. 数值对齐说明

为了保证与 `ultralytics.solutions.OCR` 逐位一致，检测器对齐了以下运行时行为：

1. **内存布局**：Ultralytics 的 `AutoBackend` 在 x86 CPU 上（MKLDNN 可用时）自动
   把模型转成 `channels_last`（NHWC）。`YOLO26TextDetector` 默认复刻该行为；
   可用 `channels_last=False` 关闭。
2. **Conv+BN 融合**：参考通过 `torch.nn.utils.fusion.fuse_conv_bn_weights` 融合；
   `YOLO26Text.fuse()` 使用同一例程，融合后的权重与参考逐位相同
   （350 个公共张量，含 166 个 conv 权重和 166 个 bias，最大差 0.0）。
3. **线程数**：参考初始化时把 torch 线程设为 8；逐位对比使用 `--threads 8`。
   日常使用可放开线程数，结果只会在末位略有差别。

验证结果：

- 同一输入 tensor、同一线程数下，两边的检测器模型输出逐位相同（最大差 0.0）；
- 同一份预测下，本实现的 `non_max_suppression_obb` 与 Ultralytics 的
  `non_max_suppression(rotated=True)`、`scale_boxes`、`xywhr2xyxyxyxy` 逐位相同
  （抽查 `39be…` 47 个框、`a8e…` 188 个框）；
- 把两个 pipeline 实际使用的 crop batch 交换喂给两个识别器，同一 batch 输出完全
  相同的文本和置信度——识别器不是差异来源；
- 最终 300 张：**300/300** 预测词多重集合一致，TP/predicted 无差异。

## 8. 与官方 77.4 的差异

- 官方 300 张列表未公开；本采样 GT 为 30,349 词，官方为 29,543 词，图片集合不同；
- 官方在 RTX PRO 6000 + Ultralytics 8.4.216 / ONNX Runtime 1.32 上测量，本记录为 CPU；
- 因此本记录的 reference F1 74.3830 **不是**官方 77.4 的直接复现，也不能逐位对齐；
- 本复现的验收目标是：同一批图片上 reference 与 PyTorch 的 word F1 一致——
  **300/300 张逐词完全相同**，TP、predicted、F1 完全相同；
- COCO-Text 只作为官方训练数据，官方没有给出 COCO-Text 精度表，因此没有跑 COCO-Text
  评测，也没有可对齐的官方数字。

## 9. 限制

- 只有 CPU 结果；GPU 路径未做实机 benchmark；
- reference 与 PyTorch 在不同时间运行，耗时含机器上其它任务的 CPU 争用，不作为性能结论；
- benchmark 本身不保存每个词的置信度；如需逐词置信度需额外运行；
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
