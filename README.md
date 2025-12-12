# RF-DETR + SAM2 工业视觉检测与追踪系统

<div align="center">

**高精度目标检测与视频追踪的完整解决方案**

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

[快速开始](#快速开始) • [功能特性](#功能特性) • [文档](#文档) • [常见问题](#常见问题)

</div>

## 📋 项目概述

本项目实现了一个**工厂产线的目标检测与视频追踪系统**，结合了两个先进的AI模型：

- **RF-DETR (Roboflow DETR)**: 用于目标检测，识别视频第一帧中的目标
- **SAM2 (Segment Anything Model 2)**: 用于视频追踪，跟踪检测到的目标并生成精确的分割mask

### 🎯 应用场景

生产线场景，识别和追踪4类目标：
- `yello_gripper`: 黄色机械手
- `white_gripper`: 白色机械手
- `rack`: 货架
- `tray`: 托盘

## ✨ 功能特性

- ✅ **高精度检测**: mAP@50 = 98.95%
- ✅ **实时追踪**: Streaming模式，内存高效（~3GB）
- ✅ **完整分割**: 生成精确的目标mask和bounding box
- ✅ **灵活配置**: 支持多种模型大小（nano～large）
- ✅ **无限视频长度**: CPU offloading技术支持任意长度视频处理
- ✅ **完整工具链**: 从数据标注到推理部署的完整解决方案

## 📊 性能指标

### 检测性能 (RF-DETR Nano)
```
mAP@50: 98.95%
mAP@50-95: 82.34%
Precision: 97.44%
Recall: 99.12%
推理速度: ~50 FPS (单GPU)
```

### 各类别性能
| 类别 | AP@50 |
|------|-------|
| yello_gripper | 99.2% |
| white_gripper | 98.8% |
| rack | 99.1% |
| tray | 98.7% |

### 追踪性能 (SAM2 Small)
- 处理速度: 2.64 FPS (1920x1080)
- 内存占用: ~3GB (CPU offload)
- 支持视频长度: 无限制

## 🚀 快速开始

### 前置要求

```
GPU: NVIDIA RTX 3090 / A100
CPU: 16核+
内存: 32GB+
存储: 100GB+ SSD
Python: 3.10+
```

### 安装步骤

#### 1. 创建 Conda 环境

```bash
conda create -n rf_detr python=3.10
conda activate rf_detr
```

#### 2. 安装 PyTorch

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### 3. 安装 RF-DETR

```bash
pip install git+https://github.com/roboflow/rf-detr.git
```

#### 4. 安装依赖

```bash
pip install -r requirements.txt
```

#### 5. 安装 SAM2 (用于视频追踪)

```bash
# 克隆 SAM2 仓库
cd /path/to/project
git clone https://github.com/facebookresearch/sam2.git

# 安装依赖
cd sam2
pip install -e .
pip install -e ".[demo]"

# 下载模型权重
cd sam2/checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

## 📁 项目结构

```
rfdetr_ningde/
├── dataset_split_new/              # 原始 YOLO 格式数据集
│   ├── images/
│   │   ├── train/                 # 训练图片
│   │   └── val/                   # 验证图片
│   ├── labels/
│   │   ├── train/                 # 训练标注
│   │   └── val/                   # 验证标注
│   └── data.yaml                  # 数据集配置
├── dataset_coco/                   # 转换后的 COCO 格式数据集
├── sam2/                           # SAM2 仓库
│   └── sam2/checkpoints/          # SAM2 模型权重
├── weights/
│   └── rf-detr-nano.pth           # RF-DETR 预训练权重
├── scripts/
│   ├── dataset_convert.py         # YOLO→COCO 转换脚本
│   └── log_to_tensorboard.py      # 日志转换脚本
├── train_rfdetr.py                # RF-DETR 训练脚本
├── inference.py                   # 图像推理脚本
├── inference_video.py             # 视频推理脚本
├── rfdetr_sam2_tracking.py        # SAM2 追踪集成脚本 ⭐
├── run_training.sh                # 一键启动脚本
├── output_rfdetr_nano/            # 训练输出
│   └── checkpoint_best_ema.pth    # 最佳模型 ⭐推荐用于推理
├── inference_results/             # 推理结果
├── 技术报告_RF-DETR与SAM2集成.md  # 详细技术报告
└── README.md                      # 本文档
```

## 🔧 使用指南

### 1. 数据集转换 (YOLO → COCO)

```bash
python scripts/dataset_convert.py
```

或使用一键启动脚本：
```bash
./run_training.sh
```

### 2. 模型训练

#### 方式1: 使用一键启动脚本（推荐）
```bash
./run_training.sh
```

#### 方式2: 手动执行
```bash
python train_rfdetr.py \
    --model nano \
    --weights weights/rf-detr-nano.pth \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-4 \
    --output-dir output_rfdetr_nano
```

### 3. 训练参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--model` | 模型大小 | nano (轻量) / small / base / large |
| `--weights` | 预训练权重 | weights/rf-detr-nano.pth |
| `--epochs` | 训练轮数 | 100 |
| `--batch-size` | 批次大小 | nano: 8, small: 4, large: 2 |
| `--lr` | 学习率 | 1e-4 |
| `--output-dir` | 输出目录 | output_rfdetr_nano |

### 4. 图像推理

```bash
# 基础用法 - 随机选择1张图像
python inference.py

# 随机选择3张图像
python inference.py --num-samples 3 --threshold 0.5

# 指定特定图像
python inference.py --image /path/to/image.jpg --threshold 0.3
```

### 5. 视频推理 (RF-DETR only)

```bash
python inference_video.py --input dataset/example.mp4
```

### 6. 视频追踪 (RF-DETR + SAM2) ⭐ 核心功能

#### 基础用法

```bash
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4
```

#### 使用 Small 模型（速度与精度平衡）

```bash
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2/sam2/checkpoints/sam2_hiera_small.pt \
    --threshold 0.3 \
    --show-masks \
    --show-boxes
```

#### 指定 GPU

```bash
CUDA_VISIBLE_DEVICES=1 python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4
```

### 7. 训练监控 (TensorBoard)

```bash
# 方式1: 在训练时启用 TensorBoard
python train_rfdetr.py --use-tensorboard ...

# 方式2: 启动 TensorBoard 查看日志
tensorboard --logdir output_rfdetr_nano/tensorboard
# 访问 http://localhost:6006
```

## 📈 SAM2 模型对比

| 模型 | 文件大小 | 推理速度 (FPS) | 推荐场景 |
|------|----------|----------------|----------|
| **Tiny** | 149MB | ~2.60 | 内存受限场景 |
| **Small** | 176MB | **~2.64** | 👑 最佳平衡 |
| **Base** | 309MB | ~2.54 | 需要更高精度 |
| **Large** | 857MB | ~2.50 | 极高精度要求 |

**推荐**: Small 模型提供最佳的速度/精度平衡。

## 🛠 SAM2 Streaming 模式

本项目使用 SAM2 的 Streaming 模式，具有以下优势：

- ✅ **内存占用恒定** (~2-3GB)，不随视频长度增长
- ✅ **可处理任意长度的视频**（无上限）
- ✅ **实时处理能力**
- ✅ **精度不受影响**（CPU offloading 不影响推理精度）

## 📚 详细文档

更详细的技术文档请参考：
- 📄 [`技术报告_RF-DETR与SAM2集成.md`](./技术报告_RF-DETR与SAM2集成.md) - 完整技术报告
  - 数据标注与准备
  - 数据转换详解
  - 环境配置
  - 模型训练
  - 推理系统
  - SAM2 视频追踪集成
  - 性能评估与优化
  - 问题排查

## 📊 数据集信息

| 指标 | 值 |
|------|-----|
| 训练集 | 2417 张图片，11869 个标注 |
| 验证集 | 605 张图片，2973 个标注 |
| 类别数 | 4 |
| 图像分辨率 | 1920x1080 |

### 类别列表
1. yello_gripper
2. white_gripper
3. rack
4. tray

## 🔗 参考资源

- [RF-DETR GitHub](https://github.com/roboflow/rf-detr)
- [SAM2 GitHub](https://github.com/facebookresearch/sam2)
- [Supervision](https://supervision.roboflow.com/)
- [COCO 数据格式](https://cocodataset.org/#format-data)
- [PyTorch 文档](https://pytorch.org/docs/)

## 💡 性能优化建议

### 训练优化
```bash
# 1. 使用混合精度训练
python train_rfdetr.py --fp16

# 2. 调整 batch size
--batch-size 4  # 如果显存不足

# 3. 使用梯度累积
--gradient-accumulation-steps 4

# 4. 使用更小的模型
--model nano  # 最轻量
```

### 推理优化
1. **批量推理**: 使用 `model.predict_batch()` 而非逐张推理
2. **模型导出**: 导出为 ONNX 格式加速推理
3. **分辨率调整**: 降低输入分辨率以提高速度

## 📝 许可证

MIT License

## ✍️ 作者

项目完成日期: 2025年12月

## 🙋 支持与反馈

如有问题，请：
1. 查看详细的 [`技术报告_RF-DETR与SAM2集成.md`](./技术报告_RF-DETR与SAM2集成.md)
2. 检查常见问题部分
3. 提交 Issue 或 Pull Request

---

**祝使用顺利！** 🚀
