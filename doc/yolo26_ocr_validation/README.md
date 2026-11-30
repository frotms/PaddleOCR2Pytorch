# YOLO26-Text + PP-OCRv6 差分验证结果

本目录保存 [tools/validation/yolo26_ocr_diff.py](../../tools/validation/yolo26_ocr_diff.py)
在 CPU 上得到的验证结果：

- `n_text/`：`yolo26n-text` 检测器 + PP-OCRv6_medium_rec，56 张图片；
- `x_text/`：`yolo26x-text` 检测器 + PP-OCRv6_medium_rec，同样 56 张图片。

每个目录包含 `summary.md`（可读报告）和 `summary.json`（含逐图指标）。
逐图的完整 OCR 结果（原方案 / 本方案 JSON）未提交到仓库，可用文末命令重新生成。

验证环境：Python 3.11.18、torch 2.15.0+cpu、ultralytics 8.4.220、
onnxruntime 1.32.0、24 线程 CPU（无 GPU）。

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
| n-text | 56 | 1963/1963 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 0.999968 | 7.00e-05 | 6.45 s | 5.91 s |
| x-text | 56 | 1889/1889 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 0.999964 | 4.25e-05 | 7.41 s | 6.69 s |

逐图指标见 `n_text/summary.json`、`x_text/summary.json`。

模型级数值一致性：

| 对比项 | n-text | x-text |
|---|---|---|
| YOLO26-Text 原始输出最大绝对误差（PyTorch vs Ultralytics，未融合） | 0.0 | 0.0 |
| PP-OCRv6 logits 最大绝对误差（PyTorch vs ONNX Runtime） | 5.48e-06 | 5.48e-06 |

## 复现

```bash
# 前置：准备 ultralytics / onnxruntime / shapely、模型文件和转换后的 .pth
# n-text，56 张
python tools/validation/yolo26_ocr_diff.py \
    --images /path/to/images \
    --det_pt yolo26n-text.pt --det_pth ptocr_yolo26n-text.pth \
    --det_cfg configs/yolo26_text/yolo26n-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --out validation/n_text

# x-text，同一批图片
python tools/validation/yolo26_ocr_diff.py \
    --images /path/to/images \
    --det_pt yolo26x-text.pt --det_pth ptocr_yolo26x-text.pth \
    --det_cfg configs/yolo26_text/yolo26x-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --out validation/x_text
```

## 说明

- 检测器的原始输出与 Ultralytics 模型逐元素完全一致（未做 Conv+BN 融合时）；
- 端到端文本在全部测试图片上与原方案一致，行号与阅读顺序一致；
- 检测多边形坐标差异约 `1e-4` 像素量级，来自 Ultralytics 推理时 Conv+BN 融合的浮点舍入；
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
  GT 词数为 **30,349**（官方报告 29,543）；
- 全量 300 张在 CPU 上约需 1.5 小时/引擎；本次在相同采样规则下跑 **30 张等距样本**
  （GT 3,244 词）：
  - ASCII 归一化：原方案与 PyTorch 均为 predicted 3,295 / TP 2,719，**word F1 = 83.16**；
  - Unicode 归一化：两者均为 **82.99**；
  - 逐图 27/30 的预测词多重集合完全相同；其余 3 张各有 1 个词因单字符识别结果不同
    （`Voyesa`/`Voyea`、`CNE`/`CNEW`、`tirmctisa`/`tirctisa`），TP 与预测词数不变，
    因此 F1 相同；这些词的识别置信度约 0.38–0.55，属于低置信度单字符翻转；
  - 平均耗时：原方案 17.44 s/图，PyTorch 18.74 s/图（CPU）。
- 逐图指标见 [`hiertext_30/summary.json`](hiertext_30/summary.json) 与
  [`hiertext_30/summary.md`](hiertext_30/summary.md)。

数据目录需包含 `gt/validation.jsonl.gz` 和 `source/validation/<image_id>.jpg`：

```bash
python tools/validation/hiertext_ocr_benchmark.py \
    --hiertext_root /path/to/hiertext --num_images 30 \
    --engine both --out validation/hiertext_30 \
    --det_pt yolo26x-text.pt --det_pth ptocr_yolo26x-text.pth \
    --det_cfg configs/yolo26_text/yolo26x-text.yml \
    --rec_onnx PP-OCRv6_medium_rec.onnx \
    --rec_pth ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --rec_cfg configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --imgsz 1280
```

原生方案与 PyTorch 方案也可分别运行后合并：

```bash
# 两个终端分别运行 --engine reference 和 --engine pytorch
python tools/validation/hiertext_ocr_benchmark.py --engine merge \
    --hiertext_root /path/to/hiertext --num_images 30 \
    --reference_dir ref_out --pytorch_dir py_out --out merged
```

> 30 张抽样与官方 300 张不是同一图片集，**83.16 不能与官方 77.4 直接比较**；
> 该复现的验收重点是同一批图片上两种实现的 word F1 完全一致。

COCO-Text 在官方方案中仅作为训练数据（Scene Text OBB 数据集），指南没有给出
COCO-Text 上的官方精度表，因此没有可对齐的“官方 COCO-Text 数字”。
