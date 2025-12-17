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
- ✅ **实时追踪**: Streaming模式，15 FPS@720p（无防抖），11-12 FPS@720p（启用防抖）
- ✅ **视频防抖**: 基于光流法的实时视频稳定 ⭐
- ✅ **轨迹可视化**: 运动轨迹显示和EMA平滑 ⭐
- ✅ **SAM2微调**: 针对工业场景的定制化模型优化
- ✅ **完整分割**: 生成精确的目标mask和bounding box
- ✅ **灵活配置**: 支持多种模型大小（nano～large）
- ✅ **无限视频长度**: CPU offloading技术支持任意长度视频处理
- ✅ **完整工具链**: 从数据标注、预处理、训练到推理部署的完整解决方案
- ✅ **自动化脚本**: 提供一键启动脚本，自动管理RTSP流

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

### 追踪性能 (SAM2 Small + 双线程优化)
- **1080p处理**: 9.29 FPS (双线程优化后,提升59%)
- **720p处理**: ~15 FPS（无防抖）
- **720p处理**: 11-12 FPS（启用防抖）
- 内存占用: ~1.8GB GPU显存
- 支持视频长度: 无限制（streaming模式）
- 架构优化: 读取和处理线程分离,GPU利用率最大化

## 🚀 快速开始

### 前置要求

```
GPU: NVIDIA RTX 3090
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
│   ├── train/
│   ├── val/
│   └── test -> val
├── processed_train/                # ⭐ SAM2微调用的预处理数据
│   ├── images/                    # 预处理后的训练图像 (1024x1024)
│   ├── annotations/               # COCO JSON格式标注文件
│   └── train_list.txt             # 训练图像列表
├── sam2/                           # SAM2 仓库
│   ├── sam2/
│   │   ├── checkpoints/           # SAM2 模型权重
│   │   ├── configs/
│   │   │   └── sam2.1_training/
│   │   │       └── sam2_hiera_s_coco_finetune.yaml  # ⭐ SAM2微调配置
│   │   └── ...
│   ├── training/
│   │   ├── dataset/
│   │   │   ├── coco_raw_dataset.py      # ⭐ COCO数据加载器
│   │   │   ├── coco_segment_loader.py   # ⭐ COCO分割掩码加载器
│   │   │   └── ...
│   │   └── ...
│   └── build_sam.py                # ⭐ 非严格检查点加载
├── sam2_logs/                      # ⭐ SAM2微调训练日志
│   └── coco_finetune/
│       ├── checkpoints/            # 微调模型权重
│       │   └── checkpoint_40.pt    # ⭐ 最终微调模型
│       └── tensorboard/            # TensorBoard日志
├── weights/
│   └── rf-detr-nano.pth           # RF-DETR 预训练权重
├── scripts/
│   ├── dataset_convert.py         # YOLO→COCO 转换脚本
│   └── log_to_tensorboard.py      # 日志转换脚本
├── train_rfdetr.py                # RF-DETR 训练脚本
├── inference.py                   # 图像推理脚本
├── inference_video.py             # 视频推理脚本
├── rfdetr_sam2_tracking.py        # SAM2 追踪集成脚本 ⭐
├── preprocess_coco_data.py        # ⭐ SAM2数据预处理脚本
├── run_training.sh                # 一键启动RF-DETR脚本
├── run_sam2_finetune.sh           # ⭐ 一键启动SAM2微调脚本
├── output_rfdetr_nano/            # 训练输出
│   ├── checkpoint_best_ema.pth    # 最佳模型 ⭐推荐用于推理
│   ├── checkpoint_best_regular.pth
│   ├── log.txt                    # 训练日志
│   └── tensorboard/               # TensorBoard日志
├── my_results/                    # ⭐ 推理结果输出
│   └── *.mp4                      # 标注视频
├── video_processing_service.py    # ⭐ 视频流处理服务
├── start_service.sh               # ⭐ 服务启动脚本
├── test_service.py                # ⭐ 服务测试客户端
├── README.md                      # 本文档
├── README_SERVICE.md              # ⭐ 服务API文档
├── QUICK_START.md                 # ⭐ 快速开始指南
├── TEST_RESULTS.md                # ⭐ 测试结果报告
├── README.dataset.txt             # 数据集说明文档
├── SAM2_FINETUNE_GUIDE.md         # SAM2微调详细指南
└── 技术报告_RF-DETR与SAM2集成.md   # 详细技术报告
```

**关键新增项说明**：
- `video_processing_service.py`: Flask视频流处理服务，支持HTTP API
- `start_service.sh`: 一键启动服务脚本
- `test_service.py`: 服务测试客户端
- `README_SERVICE.md`: 完整的服务API文档
- `QUICK_START.md`: 快速开始指南
- `TEST_RESULTS.md`: 完整的测试结果报告
- `processed_train/`: SAM2微调所需的预处理数据（图像1024×1024，COCO标注）
- `sam2_logs/`: SAM2微调过程中生成的训练检查点和日志
- `my_results/`: 最终推理结果输出目录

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

### 6. ⭐ SAM2 数据预处理与微调

#### Step 1: 数据预处理

```bash
# 预处理COCO数据集，转换为SAM2训练格式
python preprocess_coco_data.py \
    --coco-dir dataset_coco \
    --output-dir processed_train \
    --resolution 1024

# 验证输出
ls -la processed_train/images/     # 应该有13张1024x1024的图像
ls -la processed_train/annotations/ # 应该有13个JSON标注文件
```

#### Step 2: 启动SAM2微调训练

```bash
# 使用一键启动脚本（推荐）
./run_sam2_finetune.sh

# 或手动执行
cd sam2
python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

#### Step 3: 监控微调训练

```bash
tensorboard --logdir sam2_logs/coco_finetune/tensorboard
# 访问 http://localhost:6006
```

### 7. ⭐ 视频流处理服务（HTTP API + 实时追踪 + 防抖 + 双线程优化）

#### 🚀 一键启动（推荐）

```bash
# 完整启动脚本（自动启动所有服务）
./start_service.sh

# 等待5秒后启动流处理（1080p，无防抖）
no_proxy=localhost curl -X POST http://localhost:5000/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://127.0.0.1:8554/live",
    "resolution": "1080p",
    "enable_stabilization": false
  }'

# 浏览器查看处理后的视频流
# http://localhost:5000/video_feed

# 查看实时日志（显示读取/处理FPS和性能指标）
tail -f /tmp/claude/tasks/$(ls -t /tmp/claude/tasks/ | head -1)/output
```

#### 📋 分步启动（手动控制）

```bash
# 1. 启动 mediamtx (RTSP服务器) - 只需启动一次
cd RTSP
./mediamtx &

# 2. 启动 ffmpeg 推流（10 FPS）
nohup ffmpeg -re -stream_loop -1 \
  -i /home/nosudo/qianyj/rfdetr_ningde/dataset/example.mp4 \
  -r 10 -c:v libx264 -preset veryfast \
  -b:v 3M -f rtsp rtsp://127.0.0.1:8554/live \
  > /tmp/ffmpeg.log 2>&1 &

# 3. 启动视频处理服务
./start_service.sh

# 4. 启动视频流处理
no_proxy=localhost curl -X POST http://localhost:5000/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://127.0.0.1:8554/live",
    "resolution": "1080p",
    "enable_stabilization": false
  }'

# 5. 浏览器查看: http://localhost:5000/video_feed
```

#### 🎯 服务特性

- ✅ **双线程架构**: 读取和处理分离，接近10 FPS处理速度
- ✅ **HTTP API**: RESTful接口，易于集成
- ✅ **实时流处理**: 支持RTSP/本地视频/摄像头
- ✅ **分辨率配置**: 720p/1080p自由切换
- ✅ **视频防抖**: 可启用/禁用
- ✅ **轨迹可视化**: 自动绘制目标运动轨迹
- ✅ **MJPEG输出**: 浏览器直接查看
- ✅ **性能监控**: 实时显示读取/处理FPS和耗时统计

#### 📡 API端点

```bash
# 健康检查
no_proxy=localhost curl http://localhost:5000/health

# 启动流处理
no_proxy=localhost curl -X POST http://localhost:5000/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://127.0.0.1:8554/live",
    "resolution": "1080p",
    "enable_stabilization": false
  }'

# 停止流处理
no_proxy=localhost curl -X POST http://localhost:5000/stop

# 获取处理后的视频流（浏览器访问）
# http://localhost:5000/video_feed
```

#### 📊 性能监控

```bash
# 实时查看日志（显示读取/处理FPS）
tail -f /tmp/claude/tasks/$(ls -t /tmp/claude/tasks/ | head -1)/output

# 示例输出：
# [读取] 已读取 2783 帧 | FPS: 9.76 | 读取队列: 10/10
# [处理] 已处理 2659 帧 | FPS: 9.29 | 读取队列: 10/10 | 输出队列: 1/30
# [耗时] 防抖: 0.0ms | SAM2: 100.7ms | 编码: 4.0ms
```

#### 🔧 性能优化说明

**双线程架构优化**:
- **优化前**: 单线程，读取+处理串行，5.85 FPS
- **优化后**: 双线程，读取和处理并行，9.3 FPS
- **提升**: 59% 性能提升

**关键指标** (1080p):
- 读取FPS: 9.76 (接近10 FPS目标)
- 处理FPS: 9.29
- SAM2耗时: 100ms/帧
- 读取队列: 10/10 (满队列，读取不阻塞)

详细文档: [`README_SERVICE.md`](./README_SERVICE.md) | [`QUICK_START.md`](./QUICK_START.md) | [`TEST_RESULTS.md`](./TEST_RESULTS.md)

#### 离线模式（保存视频文件）

```bash
# 自动重启RTSP流并运行追踪
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.3
#                           ↑FPS ↑帧数 ↑输出  ↑轨迹 ↑bbox ↑防抖 ↑系数
#                                          长度  平滑  开启

# 参数说明：
# - 12: 输入流帧率（FPS）
# - 200: 处理帧数
# - output.mp4: 输出文件
# - 60: 轨迹长度（帧数）
# - 0.2: bbox位置平滑系数（0-1，越小越平滑）
# - 1: 启用视频防抖（1=启用, 0=禁用）
# - 0.3: 防抖平滑系数（0-1，越小越平滑）
```

#### 手动启动（分步骤）

```bash
# Step 1: 启动RTSP服务器
cd RTSP && ./mediamtx > mediamtx.log 2>&1 &

# Step 2: 推送输入流（12 FPS匹配处理速度）
ffmpeg -re -stream_loop -1 -i dataset/example_10s.mp4 \
  -r 12 -c:v libx264 -preset veryfast \
  -f rtsp rtsp://127.0.0.1:8554/live &

# Step 3: 运行追踪（带轨迹可视化 + 防抖）
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output tracked.mp4 \
  --resize 720 \
  --enable-trace \
  --trace-length 60 \
  --smooth-alpha 0.2 \
  --enable-stabilization \
  --stab-alpha 0.3 \
  --max-frames 200
```

#### 参数配置说明

| 参数 | 说明 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `--input` | 输入视频/RTSP流 | 必填 | rtsp://127.0.0.1:8554/live |
| `--output` | 输出视频文件 | 必填 | - |
| `--resize` | 缩放分辨率 | 0 | 720 |
| `--enable-trace` | 启用轨迹可视化 | false | true |
| `--trace-length` | 轨迹长度（帧） | 30 | 60 |
| `--smooth-alpha` | bbox平滑系数 | 0.3 | 0.2 |
| `--enable-stabilization` | 启用视频防抖 | false | 根据场景 |
| `--stab-alpha` | 防抖平滑系数 | 0.3 | 0.2-0.4 |
| `--max-frames` | 最大帧数 | 300 | 200-300 |

#### 配置示例

**基础追踪（无防抖）**：
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 0
```

**启用防抖（推荐）**：
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.3
```

**高抖动场景（更强防抖）**：
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.2
```

### 8. 视频追踪 (RF-DETR + SAM2) - 离线模式

#### 基础用法

```bash
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4
```

#### 使用预训练SAM2（快速）

```bash
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result_pretrained.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2/sam2/checkpoints/sam2_hiera_small.pt \
    --threshold 0.3 \
    --show-masks \
    --show-boxes
```

#### 使用微调SAM2（更好的工业场景表现） ⭐ 推荐

```bash
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result_finetuned.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2_logs/coco_finetune/checkpoints/checkpoint_40.pt \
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

### 8. 训练监控 (TensorBoard)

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

## 🛠 SAM2 Fine-tuning（模型微调）

### 微调工作流程

本项目对 SAM2 进行了微调，以适应具体的工业应用场景。整个微调流程包括：

```
1. 数据预处理 → 2. 自定义数据加载器 → 3. 配置创建 → 4. 模型训练 → 5. 推理适配
```

### 微调步骤详解

#### Step 1: 数据预处理

```bash
# 预处理脚本已自动执行，将13张图像转换为SAM2格式
# 处理内容：
# - 图像尺寸: 1920x1080 → 1024x1024 (Letterbox缩放)
# - 文件名处理: 去除特殊字符，添加数字索引
# - 掩码转换: 解码RLE → 缩放 → 重新编码
# - 边界框调整: 缩放到新坐标系

输入:  /home/nosudo/qianyj/rfdetr_ningde/train/
输出:  /home/nosudo/qianyj/rfdetr_ningde/processed_train/
```

#### Step 2: 自定义数据加载器

创建了两个新文件来支持COCO格式数据加载：

```
sam2/training/dataset/
├── coco_raw_dataset.py        # 自定义数据集加载器
└── coco_segment_loader.py     # RLE掩码加载器
```

这些加载器使SAM2能够：
- 读取COCO格式的JSON标注
- 解码并加载RLE编码的分割掩码
- 支持使用边界框作为追踪提示

#### Step 3: 训练配置

创建了 SAM2 small 模型的训练配置：

```yaml
# sam2/sam2/configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml
scratch:
  resolution: 1024
  train_batch_size: 7           # 优化后的批次大小
  num_train_workers: 4
  num_frames: 1                 # 单帧数据集
  max_num_objects: 5            # 每张图片最多5个对象
  num_epochs: 40                # 40轮训练
  base_lr: 5.0e-6               # 基础学习率
  vision_lr: 2.5e-6             # 视觉骨干学习率
```

#### Step 4: 模型训练

```bash
# 启动训练脚本
cd sam2
python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1

# 训练结果
✓ 40 epochs completed
✓ Final loss: ~0.56 (down from initial ~1.34)
✓ Checkpoints: saved every 5 epochs
✓ GPU memory: 38-39GB (optimized utilization)
✓ Training time: ~54 minutes
```

#### Step 5: 推理适配

修复了 `sam2/build_sam.py` 以支持训练检查点在推理中使用：

```python
# 关键修改: 允许非严格模型加载
model.load_state_dict(sd, strict=False)  # 忽略训练特定参数
```

### 微调配置详解

| 配置项 | 值 | 说明 |
|-------|-----|------|
| 基础模型 | sam2_hiera_small | 平衡性能和速度 |
| 训练数据 | 13张图像 × 50倍 | 数据增强 |
| 预处理 | 1024×1024 | SAM2标准分辨率 |
| 提示类型 | 100% BBox | 仅使用边界框提示 |
| 混合精度 | bfloat16 | 内存优化 |
| Offload | CPU | 减少GPU显存 |
| 批次大小 | 7 | 优化GPU利用率 |

### 微调效果

微调后的模型能够：
- ✅ 更好地识别工业场景中的具体对象（黄色/白色机械手、货架、托盘）
- ✅ 提高在特定环境下的分割精度
- ✅ 优化速度/精度权衡

## 🛠 SAM2 Streaming 模式

本项目使用 SAM2 的 Streaming 模式，具有以下优势：

- ✅ **内存占用恒定** (~2-3GB)，不随视频长度增长
- ✅ **可处理任意长度的视频**（无上限）
- ✅ **实时处理能力**
- ✅ **精度不受影响**（CPU offloading 不影响推理精度）

## 📚 详细文档

更详细的技术文档请参考：
- 📄 [`技术报告_RF-DETR与SAM2集成.md`](./技术报告_RF-DETR与SAM2集成.md) - 完整技术报告
  - 项目概述与应用场景
  - 数据标注与准备
  - 数据转换详解（YOLO → COCO）
  - 环境配置
  - RF-DETR 模型训练
  - 推理系统（图像和视频）
  - SAM2 视频追踪集成
  - SAM2 模型微调（数据预处理、自定义加载器、训练配置）
  - **完整工作流程** ⭐（第9章）
  - 性能评估与优化
  - 常见问题排查

- 📄 [`SAM2_FINETUNE_GUIDE.md`](./SAM2_FINETUNE_GUIDE.md) - SAM2微调详细指南 ⭐

- 📄 [`README.dataset.txt`](./README.dataset.txt) - 数据集说明文档 ⭐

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
1. 查看详细的 [`技术报告_RF-DETR与SAM2集成.md`](./技术报告_RF-DETR与SAM2集成.md) - 包含完整工作流程和常见问题排查
2. 查看 [`SAM2_FINETUNE_GUIDE.md`](./SAM2_FINETUNE_GUIDE.md) - 获取SAM2微调详细步骤
3. 检查 [`README.dataset.txt`](./README.dataset.txt) - 了解数据集信息
4. 提交 Issue 或 Pull Request

---

**祝使用顺利！** 🚀
