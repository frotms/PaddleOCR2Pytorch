# YOLO26-Text + PP-OCRv6 差分验证结果

本目录保存 [tools/validation/yolo26_ocr_diff.py](../../tools/validation/yolo26_ocr_diff.py)
在 CPU 上得到的验证结果：

- `n_text/`：`yolo26n-text` 检测器 + PP-OCRv6_medium_rec，56 张图片；
- `x_text/`：`yolo26x-text` 检测器 + PP-OCRv6_medium_rec，同样 56 张图片。

每个目录包含 `summary.md`（可读报告）和 `summary.json`（含逐图指标）。
逐图的完整 OCR 结果（原方案 / 本方案 JSON）未提交到仓库，可用文末命令重新生成。

验证环境：Python 3.11.18、torch 2.15.0+cpu、ultralytics 8.4.220、
onnxruntime 1.32.0、无 GPU。56 图差分与 HierText 300 图复验均使用 8 线程，
以对齐 `ultralytics.solutions.OCR`。依赖见根目录
[`requirements.txt`](../../requirements.txt)，已在全新 Python 3.11.18 venv 中验证安装。

## 测试集

- 本仓库 `doc/imgs`、`doc/imgs_en` 共 25 张 OCR 图片；
- Ultralytics OCR 文档中的 IRS Form 8802 示例图；
- 上述 6 张图片的旋转版本：90°/180°/270°/30°/−15°；
- 共 56 张，n 与 x 模型均跑全量。

## 指标

- **检测**：OBB 多边形 IoU ≥ 0.5 的一对一贪心匹配，检测 P/R/F1；
- **文本**：匹配词中文本完全一致的比例，文本 P/R/F1；
- **字符相似度**：匹配词的 `difflib` 字符相似度均值；
- **行号不一致**：匹配词行号不同的数量；
- **置信度 MAE**：匹配词识别/检测置信度平均绝对误差。

## 结果

| 模型 | 图片 | 词数（本/原） | 检测F1 | 文本F1 | 字符相似度 | 行号不一致 | 文本完全一致图片 | 多边形IoU最小 | 识别置信度MAE | 本方案耗时 | 原方案耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n-text | 56 | 1963/1963 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 1.000000 | 0.000000 | 6.33 s | 5.88 s |
| x-text | 56 | 1889/1889 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 1.000000 | 0.000000 | 6.80 s | 6.41 s |

逐图指标见 `n_text/summary.json`、`x_text/summary.json`。

模型级数值一致性：

| 对比项 | n-text | x-text |
|---|---|---|
| YOLO26-Text 原始输出最大绝对误差（PyTorch vs Ultralytics，未融合） | 0.0 | 0.0 |
| PP-OCRv6 logits 最大绝对误差（PyTorch vs ONNX Runtime） | 5.48e-06 | 5.48e-06 |

模型级检查使用未融合的 NCHW 模块，与原始 Ultralytics 模型逐元素对比；
端到端 pipeline 使用 channels_last + `fuse_conv_bn_weights`，与参考的推理路径一致。

## 复现

```bash
# 前置：准备 ultralytics / onnxruntime / shapely、模型文件和转换后的 .pth
# --threads 8 对齐 ultralytics.solutions.OCR 的线程数，保证逐位对比
# n-text，56 张
python tools/validation/yolo26_ocr_diff.py \
    --images /path/to/images \
    --det_pt yolo26n-text.pt --det_pth ptocr_yolo26n-text.pth \
    --det_cfg configs/yolo26_text/yolo26n-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --threads 8 --out validation/n_text

# x-text，同一批图片
python tools/validation/yolo26_ocr_diff.py \
    --images /path/to/images \
    --det_pt yolo26x-text.pt --det_pth ptocr_yolo26x-text.pth \
    --det_cfg configs/yolo26_text/yolo26x-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --threads 8 --out validation/x_text
```

## 说明

- 检测器的原始输出与 Ultralytics 模型逐元素完全一致（未做 Conv+BN 融合时）；
- 端到端文本在全部测试图片上与原方案一致，行号与阅读顺序一致；
- 检测多边形 IoU 最小 1.000000（对齐 channels_last 内存布局与 Conv+BN 融合公式后）；
- 识别 logits 与 ONNX Runtime 差异约 `5e-6`，为 PyTorch / ONNX 内核的浮点差异；
- 极低置信度的单字符理论上仍可能因上述数值差异翻转，报告会逐图给出 `text_f1` 与字符相似度。

完整原理与实现说明见 [YOLO26-Text + PP-OCRv6 移植文档](../doc_ch/YOLO26_OCR_Pytorch.md)。

## Ultralytics 官方 HierText 基准

Ultralytics OCR 指南的精度表使用 **HierText validation 的 300 张照片**（长边 480–1600 px），
word F1 规则为：预测/GT 词小写化、只保留字母/数字、长度 ≥ 2，在每张图内按多重集合匹配。
官方 `yolo26x-text` + PP-OCRv6、`imgsz=1280` 的结果为 **77.4**。

复现脚本：[tools/validation/hiertext_ocr_benchmark.py](../../tools/validation/hiertext_ocr_benchmark.py)。

- 数据：HierText `validation.jsonl.gz` + Open Images `ocr/validation.tgz`；
- 采样：按 `image_id` 排序、筛选长边 480–1600，再等距采样；
- Ultralytics 未公开 300 张的固定列表，因此无法逐张对齐；按同一规则抽 300 张时
  本采样 GT 词数为 **30,349**（官方报告 29,543）；
- 本次跑完 **300 张**（PyTorch 侧 8 线程对齐参考，主机 32 核）：
  - ASCII 归一化：原方案与 PyTorch 均为 predicted 31,235 / TP 22,904，
    **word F1 = 74.3830**；
  - Unicode 归一化：两者均为 **74.2625**（predicted 31,265 / TP 22,894）；
  - 逐图 **300/300** 的预测词多重集合完全相同；没有一张图的 TP 或 predicted 不同；
  - 为逐位对齐参考，检测器启用了与 Ultralytics `AutoBackend` 相同的 channels_last
    内存布局，并使用相同的 `fuse_conv_bn_weights` 融合；详见
    [`hiertext_300/README.md`](hiertext_300/README.md) 第 7 节；
  - 耗时：reference 27.72 s/图，PyTorch 23.30 s/图（不同时间运行，含机器上其它任务的
    CPU 争用，不作为性能结论）。
- 逐图指标见 [`hiertext_300/summary.json`](hiertext_300/summary.json) 与
  [`hiertext_300/summary.md`](hiertext_300/summary.md)；
- 完整步骤、数据校验和、执行命令、环境、数值对齐说明见
  [`hiertext_300/README.md`](hiertext_300/README.md)。

数据目录需包含 `gt/validation.jsonl.gz` 和 `source/validation/<image_id>.jpg`：

```bash
python tools/validation/hiertext_ocr_benchmark.py \
    --hiertext_root /path/to/hiertext --num_images 300 \
    --engine both --out validation/hiertext_300 \
    --det_pt yolo26x-text.pt --det_pth ptocr_yolo26x-text.pth \
    --det_cfg configs/yolo26_text/yolo26x-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --imgsz 1280 --threads 8
```

`--threads 8` 对齐 `solutions.OCR` 的线程数；channels_last 在 x86 CPU 上自动启用。

原生方案与 PyTorch 方案也可分别运行后合并（本次 300 张即用此方式分别运行）：

```bash
# 两个终端分别运行 --engine reference 和 --engine pytorch
python tools/validation/hiertext_ocr_benchmark.py --engine merge \
    --hiertext_root /path/to/hiertext --num_images 300 \
    --reference_dir ref_out --pytorch_dir py_out --out merged
```

> 该 300 张采样与官方 300 张列表不是同一批图片（本采样 GT 30,349 vs 官方 29,543），
> **74.3830 不能与官方 77.4 直接比较**；该复现的验收重点是同一批图片上两种实现的
> **300/300 张逐词完全一致**，TP、predicted 和 word F1 相同。

COCO-Text 在官方方案中仅作为训练数据（Scene Text OBB 数据集），指南没有给出
COCO-Text 上的官方精度表，因此没有可对齐的“官方 COCO-Text 数字”。
