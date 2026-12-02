# YOLO26-Text + PP-OCRv6 纯 PyTorch 移植

> 将 Ultralytics 的 **YOLO26-Text (OBB 检测) + PaddleOCR PP-OCRv6 (识别)** OCR 方案移植为纯 PyTorch 推理方案。  
> 运行时不再依赖 `ultralytics` 与 `onnxruntime`，识别部分复用本仓库已有的 PP-OCRv6 PyTorch 移植。

## 一、背景

Ultralytics 在 2026 年发布了 YOLO OCR 方案：

- **检测**：[YOLO26-Text](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 系列（`yolo26n/s/m/l/x-text.pt`），
  在 COCO-Text + HierText 词级数据上训练的 OBB（旋转框）检测器，单类 `text`；
- **识别**：PaddleOCR 的 **PP-OCRv6_medium_rec**，在原方案中以 ONNX Runtime 运行导出的
  `PP-OCRv6_medium_rec.onnx`；
- **后处理**：词级识别、整页方向估计、0°/180° 消歧、按行分组并输出阅读顺序。

原方案是“PyTorch 检测 + ONNX Runtime 识别”的混合方案。本移植把两部分都落到 PyTorch：

| | 原方案 | 本仓库方案 |
|---|---|---|
| 检测 | Ultralytics YOLO26-Text `.pt` | `yoloocr/` 中独立重建的 PyTorch 模型 |
| 识别 | PP-OCRv6 `.onnx` + ONNX Runtime | 本仓库 PP-OCRv6 PyTorch 实现（`pytorchocr`） |
| 运行时依赖 | `ultralytics`、`onnxruntime` | `torch`、`numpy`、`opencv-python`、`PyYAML` |
| 转换依赖 | — | `ultralytics` 仅用于读取 `.pt` 检查点 |

依赖清单见仓库根目录 [`requirements.txt`](../../requirements.txt)。纯 PyTorch 推理只需要
`torch`、`numpy`、`opencv-python`、`PyYAML`；`ultralytics`、`onnxruntime`、`shapely`
仅用于转换和与原方案做差分验证。安装步骤见下文“三、环境”。

> 说明：YOLO26-Text 的网络结构与 OCR 后处理逻辑来自 Ultralytics（**AGPL-3.0**）。
> 本目录代码是对其推理路径的重新实现，使用/分发时请遵守 AGPL-3.0；详见文末“许可证”。

## 二、目录结构

```
PaddleOCR2Pytorch/
├── yoloocr/
│   ├── yolo26_text.py        # YOLO26-Text 网络、letterbox、旋转 NMS、检测封装
│   ├── ppocr_v6.py           # PP-OCRv6 识别封装（复用 pytorchocr 的 BaseModel）
│   └── ocr.py                # 整页 OCR：方向估计、0/180 消歧、行分组、阅读顺序
├── converter/
│   ├── yolo26_text_converter.py          # Ultralytics .pt -> PyTorch .pth
│   └── ppocr_v6_rec_converter.py         # 已有：PP-OCRv6 .pdparams -> .pth
├── configs/
│   └── yolo26_text/
│       ├── yolo26n-text.yml  # 架构与 scale
│       ├── yolo26s-text.yml
│       ├── yolo26m-text.yml
│       ├── yolo26l-text.yml
│       └── yolo26x-text.yml
├── tools/
│   ├── infer/predict_yolo26_ocr.py       # 推理命令行
│   └── validation/yolo26_ocr_diff.py     # 与原方案的差分验证
└── doc/doc_ch/YOLO26_OCR_Pytorch.md      # 本文档
```

## 三、环境

推荐 Python 3.11+。本移植的验证环境为：

```text
Python 3.11.18
torch 2.15.0+cpu / torchvision 0.29.2+cpu
ultralytics 8.4.220
onnxruntime 1.32.0
CPU（8 线程，无 GPU）
```

依赖已固定在仓库根目录 [`requirements.txt`](../../requirements.txt)：

```bash
python -m venv /path/to/venv
source /path/to/venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 已在全新的 Python 3.11.18 venv 中验证（2026-12-02）：所有依赖
安装成功；未安装 PaddlePaddle 时，pickle 回退转换出的 PP-OCRv6 权重与已验证模型
逐位相同（418 个 key，最大差 0.0）；单图差分 text F1 = 1.0。传递依赖未全部锁定，
识别置信度 MAE 约 `2e-6`、多边形 IoU 约 `1e-11` 的末位差异。

本仓库 PP-OCRv6 的转换脚本在未安装 PaddlePaddle 时会直接读取 `.pdparams`
（pickle 格式的 NumPy 字典），因此转换不需要安装 `paddlepaddle`。**只对可信的
官方模型文件使用该回退**：`pickle.load` 可以执行任意代码。

## 四、模型下载

```bash
# YOLO26-Text（按需选择 n/s/m/l/x）
wget https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-text.pt

# 识别模型：训练权重（用于转换）
wget https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams

# 原方案对照用 ONNX（仅验证时需要）
wget https://github.com/ultralytics/assets/releases/download/v8.4.0/PP-OCRv6_medium_rec.onnx
```

## 五、模型转换

### 5.1 YOLO26-Text

```bash
python converter/yolo26_text_converter.py \
    --src_model_path=yolo26x-text.pt \
    --yaml_path=configs/yolo26_text/yolo26x-text.yml \
    --save_path=ptocr_yolo26x-text.pth \
    --verify
```

`--verify` 会在固定输入上对比转换后模型与 Ultralytics 原模型的原始输出：

```
loaded 1176 tensors
parameters: 62.629 M
output shape: (1, 6, 8400)
verify vs ultralytics: max=0.000e+00 mean=0.000e+00
```

> 转换脚本需要 `ultralytics` 读取 `.pt` 检查点；推理不需要。
> 若需要其他规格，只需替换 `--src_model_path` 与对应的 `--yaml_path`。

YOLO26-Text 的 BatchNorm 使用 `eps=1e-3`（非 PyTorch 默认的 `1e-5`），
已写入 `configs/yolo26_text/*.yml` 的 `Architecture.bn_eps`。

### 5.2 PP-OCRv6 识别模型

```bash
python converter/ppocr_v6_rec_converter.py \
    --yaml_path=configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml \
    --src_model_path=PP-OCRv6_medium_rec_pretrained.pdparams
# 输出 ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth
```

该模型此前已移植，详见 [PP-OCRv6 移植指南](../../skills/PP-OCRv6_porting_guide.md)。
导出会丢弃训练专用的 `head.gtc_head.*` / `head.before_gtc.*` 分支，识别 output 为
`(B, T, 18710)`，字符集 = blank + 18708 字符 + space。

## 六、推理

### 6.1 命令行

```bash
python tools/infer/predict_yolo26_ocr.py \
    --image_dir=doc/imgs_en \
    --det_model_path=ptocr_yolo26x-text.pth \
    --det_config_path=configs/yolo26_text/yolo26x-text.yml \
    --rec_model_path=ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth \
    --save_json=output/yolo26_ocr \
    --save_img=output/yolo26_ocr
```

常用参数（默认值与 Ultralytics OCR 对齐）：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--imgsz` | 1280 | 检测输入；实际尺寸取 `min(1280, ceil(max(H,W)/32)*32)` |
| `--conf` | 0.25 | 检测置信度阈值 |
| `--iou` | 0.5 | 旋转 NMS 的 ProbIoU 阈值 |
| `--max_det` | 1000 | 每图最大词数 |
| `--rec_batch_size` | 8 | 识别按宽度排序后分批大小 |

### 6.2 Python API

```python
import cv2
from yoloocr import YOLO26OCR

ocr = YOLO26OCR(
    "ptocr_yolo26x-text.pth",
    "configs/yolo26_text/yolo26x-text.yml",
    "ptocr_v6_rec_PP-OCRv6_medium_rec_pretrained.pth",
    "configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml",
    device="cpu",
)
words = ocr(cv2.imread("page.jpg"))
for w in words:
    print(w["line"], w["text"], w["confidence"], w["detection_confidence"])
```

每个词包含：

```python
{
    "text": str,                 # 识别文本
    "confidence": float,         # 识别置信度（CTC 非 blank 字符均值）
    "detection_confidence": float,
    "detection_index": int,      # 对应检测结果索引（NMS 后顺序）
    "line": int,                 # 阅读顺序中的行号
    "polygon": [[x, y] * 4],     # 原图坐标系 OBB 四角
}
```

## 七、实现要点

### 7.1 检测（`yoloocr/yolo26_text.py`）

- 重建 YOLO26 OBB 推理所需模块：`Conv`、`DWConv`、`Bottleneck`、`C3k/C3k2`、
  `C2PSA/PSABlock/Attention`、`SPPF`、`OBB26`；
- 参数名与 Ultralytics 完全一致（`model.0...model.23`），转换后的 `state_dict` 可直接 `strict=True` 加载；
- Conv+BN 在推理前融合（与 Ultralytics `fuse()` 一致）；x86 CPU 上自动使用 `channels_last` 内存布局（与 `AutoBackend` 一致）；
- **预处理**：Ultralytics 对单图使用 `rect` 模式 letterbox（只补齐到 stride 的倍数，不强制方形），
  本实现同样使用 `auto=True`，否则锚点会因非 32 倍数的居中 padding 发生偏移；
- **后处理**：YOLO26-Text 检查点含 one-to-one head，但 Ultralytics 默认 `nms=None`
  仍走 one-to-many + 旋转 NMS。本实现默认一致：`conf=0.25`、`iou=0.5`、
  ProbIoU + Fast-NMS、`max_det=1000`；
- 也支持 `end2end=True`（one-to-one top-k，无 NMS），但默认关闭。

### 7.2 识别（`yoloocr/ppocr_v6.py`）

- 输入裁剪块高度 48，宽度 `min(3200, round(48*W/H))`；
- 长宽比 `H >= 1.5*W` 的竖排裁剪旋转 90°；
- 按宽度排序，batch=8，右补零到 `max(320, batch 内最大宽度)`；
- 归一化 `(x/255 - 0.5)/0.5`，CTC 贪心解码（去 blank、去连续重复），
  置信度为保留字符的均值；
- 默认使用 TorchScript `optimize_for_inference`，CPU 上约 3.7× 加速，logits 最大差异约 `5e-6`。

### 7.3 整页 OCR（`yoloocr/ocr.py`）

与 `ultralytics.solutions.OCR` 一致：

1. 由各词 OBB 长边计算整页方向（按伸长量加权，长宽比 < 2 的词不投票）；
2. 分别尝试 `angle` 与 `angle+π` 两个方向；
3. 每个方向取最宽的 8 个词识别，比较平均置信度，选择更可信的 0°/180°；
4. 对旋转后页面按 OBB 仿射裁剪每个词；
5. 按基线带分行，行内按 x 排序，遇到大于 1.5 倍行高的水平间隔拆分为新行；
6. 输出原图坐标系下的词、行号与阅读顺序。

## 八、精度验证

**精度摘要**

| 验证 | 结果 |
|---|---|
| 56 图差分（n / x） | **56/56** 文本完全一致；检测/文本 F1 = **1.0**；多边形 IoU 最小 **1.000000**；识别/检测置信度 MAE = **0** |
| HierText 300 图 | **300/300** 逐词一致；ASCII word F1 **74.3830**、Unicode **74.2625**（原方案与 PyTorch 相同） |
| 模型级 | 检测器原始输出最大差 **0.0**；PP-OCRv6 logits 最大差 **5.48e-6** |

详细数据见 8.1–8.4。官方 HierText 77.4 使用的是未公开的另一批 300 张图片，
不能与本复现的 74.3830 直接比较。

验证脚本：[`tools/validation/yolo26_ocr_diff.py`](../../tools/validation/yolo26_ocr_diff.py)。
它在同一批图片上分别运行：

- **原方案**：`ultralytics.solutions.OCR`（YOLO26-Text `.pt` + PP-OCRv6 `.onnx` / ONNX Runtime）；
- **本方案**：`yoloocr.YOLO26OCR`（纯 PyTorch）。

指标定义：

- 检测：按 OBB 多边形 IoU ≥ 0.5 做一对一贪心匹配，计算检测 P/R/F1；
- 文本：匹配词中文本完全一致的比例，计算文本 P/R/F1；
- 字符相似度：匹配词文本的 `difflib.SequenceMatcher` 比值均值；
- 行一致性：匹配词的行号不一致数量；
- 置信度 MAE：匹配词的识别/检测置信度平均绝对误差。

### 8.1 模型级数值一致性

| 对比项 | 输入 | 最大绝对误差 |
|---|---|---|
| YOLO26-Text 原始输出（PyTorch vs Ultralytics，未融合） | 固定图像 / 640×640 零输入 | **0.0** |
| PP-OCRv6 logits（PyTorch vs ONNX Runtime） | 48×320 / 48×800 随机输入 | **4.35e-06 / 5.48e-06** |

`yolo26n/s/m/l/x-text` 五个规格均通过 `converter/yolo26_text_converter.py --verify`，
检测器原始输出与 Ultralytics 模型逐元素一致（最大绝对误差 `0.0`）。

### 8.2 端到端差分

测试集：本仓库 `doc/imgs`、`doc/imgs_en` 的 25 张 OCR 图片，
Ultralytics 文档中的 IRS Form 8802 示例图，以及其中 6 张的旋转版本
（90°/180°/270°/30°/−15°），共 56 张；`yolo26n-text` 与 `yolo26x-text` 均跑完整 56 张。

结果汇总（逐图指标见 [doc/yolo26_ocr_validation](../yolo26_ocr_validation/README.md)）：

| 模型 | 图片 | 词数（本/原） | 检测F1 | 文本F1 | 字符相似度 | 行号不一致 | 文本完全一致图片 | 多边形IoU最小 | 识别置信度MAE |
|---|---|---|---|---|---|---|---|---|---|
| n-text | 56 | 1963/1963 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 1.000000 | 0.000000 |
| x-text | 56 | 1889/1889 | 1.000000 | 1.000000 | 1.000000 | 0 | 56 | 1.000000 | 0.000000 |

### 8.3 结果说明

- 检测多边形与 Ultralytics 原方案对齐，多边形 IoU 最小值 n / x 均为 **1.000000**；
- 文本结果在**全部**测试图片上与参考方案 100% 完全一致（n 56/56，x 56/56），
  1963 / 1889 个词的检测与文本 F1 均为 1.0；
- 识别 logits 与 ONNX Runtime 仍有约 `5e-6` 的浮点差异；本测试集未出现字符翻转，
  但理论上极低置信度的单字符仍可能受影响，报告会逐图列出；
- 行号、阅读顺序与原方案完全一致（行号不一致数 0）。

### 8.4 Ultralytics 官方 HierText 基准复现

Ultralytics OCR 指南的精度基准使用 **HierText validation 的 300 张照片**（长边 480–1600 px），
官方指标为 word F1（`yolo26x-text` + PP-OCRv6，`imgsz=1280` 时为 **77.4**）：
预测词与 GT 词均小写化、只保留字母/数字、长度 ≥ 2，在每张图内按多重集合匹配（不考虑位置）。

复现脚本：[`tools/validation/hiertext_ocr_benchmark.py`](../../tools/validation/hiertext_ocr_benchmark.py)。

- 数据：HierText `validation.jsonl.gz` + Open Images `ocr/validation.tgz`；
- 采样：按 `image_id` 排序，筛选长边 480–1600，再等距取图；
- Ultralytics 官方未公开 300 张的固定列表，无法逐张对齐；按上述规则抽 300 张时
  本采样 GT 词数为 **30,349**（官方报告为 29,543）；
- 本次已跑完该 **300 张**采样（PyTorch 侧 8 线程对齐参考）：
  - ASCII 归一化：GT 30,349 词；原方案与 PyTorch 均为 predicted 31,235 / TP 22,904，
    word F1 = **74.3830**；
  - Unicode 归一化：两者均为 **74.2625**（predicted 31,265 / TP 22,894）；
  - 逐图 **300/300** 的预测词多重集合完全相同；没有一张图的 TP 或 predicted 不同；
  - 为逐位对齐参考，检测器自动启用与 Ultralytics `AutoBackend` 相同的
    **channels_last** 内存布局，并使用相同的 `fuse_conv_bn_weights` 融合；
    逐位对比使用 `--threads 8` 对齐参考的线程数；
  - 耗时：reference 27.72 s/图，PyTorch 23.30 s/图（不同时间运行，含 CPU 争用，
    不作为性能结论）；
- 逐图结果见 [doc/yolo26_ocr_validation/hiertext_300/](../yolo26_ocr_validation/hiertext_300/)；
  完整步骤、数据校验和、执行命令、环境、数值对齐说明见该目录的
  [README.md](../yolo26_ocr_validation/hiertext_300/README.md)。

> 该 300 张采样与官方 300 张列表不是同一批图片（本采样 GT 30,349 vs 官方 29,543），
> **74.3830 不能与官方 77.4 直接比较**。本次验收重点是：在同一批图片上，
> 原方案与 PyTorch 的 300/300 张逐词完全一致，TP、predicted 和 word F1 相同。

> COCO-Text 在官方方案中只作为训练数据（Scene Text OBB 数据集），指南没有给出
> COCO-Text 上的官方精度表；如需 COCO-Text 评测，可用同一脚本的指标在 COCO-Text val
> 上运行，但没有可对齐的官方数字。

## 九、性能

CPU（本机 8 线程，无 GPU）：

| 项目 | 原方案 | 本方案 |
|---|---|---|
| YOLO26n-Text 检测 | ~0.1–0.2 s | ~0.1–0.2 s |
| YOLO26x-Text 检测 | — | ~1.2 s |
| 端到端，n，56 图平均 | 5.88 s | 6.33 s |
| 端到端，x，56 图平均 | 6.41 s | 6.80 s |

说明：识别是主要耗时项；PyTorch 的 CPU 卷积内核弱于 ONNX Runtime，x 模型差距更明显。
实际耗时随 CPU、词数与文本行宽度变化。TorchScript 优化已默认开启（约 3.7× 加速）；
可用 `--no_optimize` 关闭。

### 9.1 GPU 路径说明

验证环境没有 GPU，因此 GPU 路径只做了静态审查，未做实机 benchmark。审查后确认/修正：

- YOLO26-Text 的 `head.stride` 改为 **non-persistent buffer**，`model.to("cuda")` 时随模型一起移动，
  不进入转换后的 `state_dict`；
- `make_anchors` 的 `torch.arange` 显式使用特征图 device；旋转 NMS 的空结果张量使用输入 device；
- 检测输出在返回 NumPy 前统一 `.cpu()`；
- PP-OCRv6 的前向无 CPU 硬编码张量；TorchScript 在**目标 device** 上 trace/freeze
  （失败则回退 eager），输出 `.cpu().numpy()`；
- 识别模型的 LightSVTR 使用 `mixer="Global"`（`HW=None`），不会触发仅支持 CPU 的 Local mask 分支。

使用方式：

```python
ocr = YOLO26OCR(..., device="cuda")
```

当前实现为 FP32；未提供 FP16 开关。若需要 FP16/TensorRT，建议在 PyTorch 之外单独评估精度与许可证。

## 十、许可证与合规

### 10.1 第三方组件清单

| 组件 | 来源 | 许可证 | 本仓库中的位置 |
|---|---|---|---|
| YOLO26-Text 模型结构、权重、OCR 后处理算法 | [Ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | `yoloocr/yolo26_text.py`、`yoloocr/ocr.py`、`configs/yolo26_text/`、转换后的 `yolo26*-text` 权重 |
| PP-OCRv6 模型、识别算法 | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | Apache-2.0 | `pytorchocr/`、`configs/rec/PP-OCRv6/`、转换脚本 |
| 本仓库其他代码 | frotms/PaddleOCR2Pytorch | Apache-2.0 | 仓库根目录 |

> 本分支采用**混合许可 + 目录级隔离**：`yoloocr/` 是独立的 AGPL-3.0 组件
> （自带 [`yoloocr/LICENSE`](../../yoloocr/LICENSE)），`configs/yolo26_text/`、转换脚本、
> 导入 `yoloocr` 的入口/验证脚本以及分发时的 YOLO26-Text 权重同属该组件；
> 其余代码（含 `pytorchocr/`、PP-OCRv6）仍按根目录 Apache-2.0 分发。
> 根 `LICENSE` 不会把 AGPL 组件重新授权为 Apache-2.0。以上为技术说明，不构成法律意见。
> 完整清单见仓库根目录 [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)。

### 10.2 隔离边界与合规说明

**当前策略：隔离 AGPL 组件。**

- **AGPL-3.0 组件**：`yoloocr/`（含 `LICENSE`）、`configs/yolo26_text/`、
  `converter/yolo26_text_converter.py`、`tools/infer/predict_yolo26_ocr.py`、
  `tools/validation/yolo26_ocr_diff.py`、`tools/validation/hiertext_ocr_benchmark.py`，
  以及分发时的 YOLO26-Text 权重（仓库未提交）。
- **Apache-2.0**：`pytorchocr/`、`configs/rec/PP-OCRv6/`、PP-OCRv6 转换脚本、
  `ptstructure/` 等其余代码。

**Git 分支不是许可证边界**：AGPL 义务跟随上述文件/权重，无论它们位于哪个分支。
本分支若公开、合并或打包，组件仍受 AGPL-3.0 约束；若要让 `main` 保持纯 Apache-2.0，
不要把这些文件合并进 `main`，或把组件拆到独立仓库/进程。若改为“整个组合作品按
AGPL-3.0 分发”，则需同步替换根 `LICENSE` 并满足 AGPL 的源码与网络条款。

其他备选方案：

1. **购买 Ultralytics 商业许可**：按商业条款使用 YOLO26-Text 与相关代码，
   再按仓库原有许可证分发。
2. **替换 AGPL 检测器**：保留 Apache-2.0 的 PP-OCRv6 识别，改用许可兼容的文本检测器
   （例如 PaddleOCR DB 检测），代价是放弃 YOLO26-Text 的精度/速度特性。
3. **独立仓库/进程**：进一步把 AGPL 组件拆到单独仓库或服务，仅通过 CLI/网络接口调用；
   是否构成组合作品需由法务确认。

PP-OCRv6 模型与识别算法来自
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0），
移植细节见 [PP-OCRv6_porting_guide.md](../../skills/PP-OCRv6_porting_guide.md)。

## 十一、参考（References）

1. Ultralytics, *YOLO OCR – Scene Text Detection and Recognition with YOLO26*:
   https://docs.ultralytics.com/guides/ocr/
2. Ultralytics Blog, *OCR in Python with Ultralytics YOLO26*:
   https://www.ultralytics.com/blog/yolo-ocr-python
3. Ultralytics repository (AGPL-3.0): https://github.com/ultralytics/ultralytics
4. Ultralytics OCR solution source:
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/solutions/ocr.py
5. Ultralytics YOLO26 model docs: https://docs.ultralytics.com/models/yolo26
6. Ultralytics YOLO26 product page: https://www.ultralytics.com/yolo/yolo26
7. YOLO26-Text model assets (v8.4.0):
   https://github.com/ultralytics/assets/releases/tag/v8.4.0
8. Ultralytics rotated NMS / ProbIoU:
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/nms.py  
   https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/metrics.py
9. ProbIoU paper: https://arxiv.org/pdf/2106.06072v1.pdf
10. PaddleOCR repository: https://github.com/PaddlePaddle/PaddleOCR
11. PP-OCRv6 文档:
    https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.md
12. PP-OCRv6_medium_rec 模型页: https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec
13. PP-OCRv6_medium_rec 训练权重:
    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams
14. PytorchOCR 仓库: https://github.com/frotms/PaddleOCR2Pytorch
15. 本仓库 PP-OCRv6 移植指南: [skills/PP-OCRv6_porting_guide.md](../../skills/PP-OCRv6_porting_guide.md)
16. Ultralytics AGPL-3.0 license:
    https://github.com/ultralytics/ultralytics/blob/main/LICENSE
17. HierText dataset (Google Research):
    https://github.com/google-research-datasets/hiertext
18. Ultralytics Scene Text OBB dataset (COCO-Text + HierText):
    https://docs.ultralytics.com/datasets/obb/scene-text/
19. COCO-Text dataset:
    https://bgshih.github.io/cocotext/
