# RF-DETR + SAM2 工业视觉检测与追踪系统 - 完整技术报告

## 目录
1. [项目概述](#项目概述)
2. [数据标注与准备](#数据标注与准备)
3. [数据转换](#数据转换)
4. [环境配置](#环境配置)
5. [模型训练](#模型训练)
6. [推理系统](#推理系统)
7. [SAM2视频追踪集成](#sam2视频追踪集成)
8. [SAM2模型微调](#sam2模型微调)
9. [实时追踪系统](#实时追踪系统)
10. [轨迹可视化与平滑](#轨迹可视化与平滑)
11. [视频防抖](#视频防抖)
12. [视频流处理服务](#视频流处理服务)
13. [性能评估与优化](#性能评估与优化)
14. [完整代码参考](#完整代码参考)

---

## 1. 项目概述

### 1.1 系统架构

本项目实现了一个**宁德时代项目的目标检测与视频追踪系统**，结合了两个先进的AI模型：

- **RF-DETR (Roboflow DETR)**: 用于目标检测，识别视频第一帧中的目标
- **SAM2 (Segment Anything Model 2)**: 用于视频追踪，跟踪检测到的目标并生成精确的分割mask

### 1.2 应用场景

宁德工业生产线场景，识别和追踪4类目标：
- `yello_gripper`: 黄色机械手
- `white_gripper`: 白色机械手
- `rack`: 货架
- `tray`: 托盘

### 1.3 系统特点

- ✅ 高精度检测：mAP@50 = 98.95%
- ✅ 实时追踪：支持streaming模式，内存效率高
- ✅ 完整分割：生成精确的目标mask和bounding box
- ✅ 轨迹可视化：支持运动轨迹显示和平滑处理
- ✅ 视频防抖：基于光流法的实时视频稳定
- ✅ HTTP服务：RESTful API，支持远程调用 ⭐ 新增
- ✅ 高性能：720p@15 FPS 实时处理
- ✅ 灵活配置：支持多种模型大小和精度要求

---

## 2. 数据标注与准备

### 2.1 数据集规模

```
数据集统计信息:
├── 训练集: 2417张图片，11869个标注
├── 验证集: 605张图片，2973个标注
├── 类别数: 4
└── 图像分辨率: 1920x1080
```

### 2.2 标注工具与格式

**推荐标注工具**:
- **Roboflow**: 在线标注平台，支持团队协作
- **LabelImg**: 开源本地标注工具

**标注格式**: YOLO格式（txt文件）
```
格式: <class_id> <x_center> <y_center> <width> <height>
示例: 0 0.5123 0.6234 0.1234 0.2345
注意: 所有坐标都是归一化的 (0-1)
```

### 2.3 数据目录结构

```
dataset_split_new/
├── images/
│   ├── train/          # 2417张训练图片
│   │   ├── frame_0001.jpg
│   │   ├── frame_0002.jpg
│   │   └── ...
│   └── val/            # 605张验证图片
│       ├── frame_2800.jpg
│       └── ...
├── labels/
│   ├── train/          # 对应的YOLO标注文件
│   │   ├── frame_0001.txt
│   │   └── ...
│   └── val/
│       └── ...
├── data.yaml           # 数据集配置文件
└── classes.txt         # 类别名称列表
```

### 2.4 data.yaml 配置示例

```yaml
# data.yaml
path: /home/nosudo/qianyj/rfdetr_ningde/dataset_split_new
train: images/train
val: images/val
test: images/val

nc: 4  # 类别数量
names: ['yello_gripper', 'white_gripper', 'rack', 'tray']
```

---

## 3. 数据转换

### 3.1 YOLO → COCO 格式转换

RF-DETR需要**Roboflow COCO格式**，我们使用 **Supervision库** 进行自动转换。

### 3.2 转换脚本

参考代码: `scripts/dataset_convert.py`

该脚本使用 Supervision 库将 YOLO 格式转换为 Roboflow COCO 格式，主要功能包括：
- 从指定的 YOLO 标注目录加载数据集
- 转换为 COCO 格式并保存标注 JSON
- 为验证集和测试集创建符号链接

**核心流程**：
1. 加载 YOLO 格式数据集（使用 `sv.DetectionDataset.from_yolo`）
2. 转换为 COCO 格式（使用 `dataset.as_coco`）
3. 创建 valid 和 test 目录的符号链接

### 3.3 一键转换命令

```bash
# 方式1: 使用脚本
python scripts/dataset_convert.py

# 方式2: 使用一键启动脚本（推荐）
./run_training.sh  # 会自动转换并开始训练
```

---

## 4. 环境配置

### 4.1 硬件要求

```
推荐配置:
├── GPU: NVIDIA RTX 3090 / A100 (24GB显存)
├── CPU: 16核+
├── 内存: 32GB+
└── 存储: 100GB+ SSD

最低配置:
├── GPU: NVIDIA GTX 1080 Ti (11GB显存)
├── CPU: 8核+
├── 内存: 16GB+
└── 存储: 50GB+ SSD
```

### 4.2 依赖安装

```bash
# 创建新环境
conda create -n rf_detr python=3.10
conda activate rf_detr

# 安装所有依赖
pip install -r requirements.txt

# 安装 SAM2
cd /path/to/project
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
pip install -e ".[demo]"

# 下载模型权重
cd checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
```

---

## 5. 模型训练

### 5.1 下载预训练权重

```bash
python weights_download.py
```

### 5.2 训练脚本参考

参考代码: `train_rfdetr.py`

### 5.3 一键训练命令

```bash
./run_training.sh
```

### 5.4 训练结果

```
最终训练结果:
├── mAP@50: 98.95% ⭐
├── mAP@50-95: 82.34%
├── Precision: 97.44%
└── Recall: 99.12%

各类别AP@50:
├── yello_gripper: 99.2%
├── white_gripper: 98.8%
├── rack: 99.1%
└── tray: 98.7%
```

---

## 6. 推理系统

### 6.1 图像推理

```bash
# 基础用法
python inference.py

# 随机选择3张图像
python inference.py --num-samples 3 --threshold 0.5

# 指定特定图像
python inference.py --image /path/to/image.jpg --threshold 0.3
```

### 6.2 视频推理

```bash
python inference_video.py --input dataset/example.mp4 --output result.mp4
```

---

## 7. SAM2视频追踪集成

### 7.1 系统架构

```
工作流程:
1. RF-DETR 检测第一帧目标 → bbox + class + confidence
2. 转换为 SAM2 prompts → bbox作为提示
3. SAM2 初始化追踪 → 在第一帧添加prompts
4. SAM2 streaming追踪 → 逐帧生成mask和bbox
5. 可视化输出 → mask + bbox + labels
```

### 7.2 使用说明

```bash
# 使用默认配置
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --output result.mp4

# 使用small模型
python rfdetr_sam2_tracking.py \
    --input dataset/example.mp4 \
    --sam2-config sam2_hiera_s.yaml \
    --sam2-checkpoint sam2/checkpoints/sam2_hiera_small.pt \
    --threshold 0.3
```

---

## 8. SAM2模型微调

### 8.1 数据预处理

```bash
python preprocess_coco_data.py \
    --coco-dir dataset_coco \
    --output-dir processed_train \
    --resolution 1024
```

### 8.2 微调训练

```bash
./run_sam2_finetune.sh

# 或手动执行
cd sam2
python training/train.py \
  -c configs/sam2.1_training/sam2_hiera_s_coco_finetune.yaml \
  --use-cluster 0 \
  --num-gpus 1
```

### 8.3 训练结果

```
训练过程:
├── 总轮数: 40 epochs
├── 训练损失: 1.34 → 0.56 (58%降低)
├── GPU利用率: 95% (38-39GB/40GB)
└── 训练时间: ~54分钟
```

---

## 9. 实时追踪系统

### 9.1 系统特点

基于 **SAM2 CameraPredictor** 实现真正的实时追踪：

- ✅ 直接内存处理，无需保存临时文件
- ✅ 独立线程读取RTSP流，保持最新帧
- ✅ 支持RTSP输入流和本地视频文件
- ✅ 自动GPU数据传输优化
- ✅ 支持分辨率缩放加速（720p@15 FPS）

### 9.2 核心脚本

**文件**: `rfdetr_sam2_save_video.py`

**主要功能**：
1. **RTSPReader**: 独立线程读取RTSP流，保持最新帧
2. **SAM2Tracker**: 基于CameraPredictor的实时追踪器
3. **GPU优化**: 直接在GPU上处理数据，避免CPU-GPU传输开销

### 9.3 使用示例

```bash
# 激活环境
source ~/miniconda3/bin/activate rf_detr
cd /home/nosudo/qianyj/rfdetr_ningde

# 基础使用
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output tracked.mp4 \
  --resize 720 \
  --max-frames 200

# 从本地文件
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input dataset/example_10s.mp4 \
  --output tracked.mp4 \
  --resize 720
```

### 9.4 RTSP推流设置

#### 步骤1: 启动 mediamtx

```bash
cd RTSP
./mediamtx > mediamtx.log 2>&1 &
```

#### 步骤2: 推送输入流

```bash
ffmpeg -re -stream_loop -1 \
  -i dataset/example_10s.mp4 \
  -c copy -f rtsp rtsp://127.0.0.1:8554/live &
```

#### 步骤3: 运行追踪

```bash
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output tracked.mp4 \
  --resize 720
```

### 9.5 性能对比

| 配置 | 分辨率 | 处理速度 | 说明 |
|------|--------|---------|------|
| 原始 | 1080p | ~3 FPS | 基准 |
| 优化1 | 720p | ~14 FPS | resize + image_size=512 |
| 优化2 | 720p + 轨迹 | ~15 FPS | 添加轨迹可视化 |

---

## 10. 轨迹可视化与平滑

### 10.1 轨迹可视化

**功能**: 使用 `supervision.TraceAnnotator` 显示目标的历史移动轨迹

**特点**:
- 彩色轨迹线，不同对象使用不同颜色
- 轨迹自动淡化
- 可自定义轨迹长度

### 10.2 位置平滑

**问题**: 追踪框抖动导致轨迹不流畅

**解决方案**: 指数加权移动平均（EMA）

```python
smoothed_pos = alpha * current_pos + (1 - alpha) * previous_pos
```

**平滑系数**:
- **0.1**: 极度平滑，轻微延迟
- **0.2**: ✅ 推荐，最佳平衡
- **0.3**: 适中，快速响应
- **0.4+**: 高速运动场景

### 10.3 使用方法

```bash
# 基础轨迹追踪
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output output.mp4 \
  --resize 720 \
  --enable-trace \
  --trace-length 60 \
  --smooth-alpha 0.2

# 一键启动脚本
./run_tracking_with_trace.sh [帧数] [输出文件] [轨迹长度] [平滑系数]

# 示例
./run_tracking_with_trace.sh 200 output.mp4 60 0.2
```

### 10.4 完整参数说明

| 参数 | 说明 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `--input` | 输入视频/RTSP流 | 必填 | - |
| `--output` | 输出文件 | 必填 | - |
| `--resize` | 缩放分辨率 | 0 | 720 |
| `--enable-trace` | 启用轨迹 | false | true |
| `--trace-length` | 轨迹长度（帧） | 30 | 60 |
| `--smooth-alpha` | 平滑系数 | 0.3 | 0.2 |
| `--max-frames` | 最大帧数 | 300 | 200-300 |
| `--bf16` | bfloat16加速 | false | 可选 |

### 10.5 效果对比

| 配置 | 轨迹抖动 | 响应速度 | 视觉效果 |
|------|---------|---------|---------|
| 无平滑 | 明显 | 最快 | ⚠️ |
| smooth=0.3 | 轻微 | 快 | ✅ |
| smooth=0.2 | 极少 | 适中 | ✅✅ |
| smooth=0.1 | 几乎无 | 略慢 | ✅ |

---

## 11. 视频防抖

### 11.1 功能概述

视频防抖（Video Stabilization）用于减少相机抖动对追踪质量的影响，特别适用于手持设备、移动平台或震动环境。

**核心特点**：
- ✅ 基于光流法的实时防抖
- ✅ 使用EMA平滑相机运动
- ✅ 自动边界修复
- ✅ 性能影响约5-10%

### 11.2 技术原理

**防抖流程**：
```
输入帧 → 特征点提取 → 光流计算 → 仿射变换估计 → EMA平滑 → 应用变换 → 输出稳定帧
```

**关键步骤**：

1. **特征点提取**：使用 `goodFeaturesToTrack` 提取角点
2. **光流计算**：使用 `calcOpticalFlowPyrLK` 计算帧间运动
3. **仿射变换估计**：使用 `estimateAffine2D` 估计相机运动矩阵
4. **EMA平滑**：对变换矩阵进行平滑
   ```python
   smoothed_transform = alpha * current_transform + (1-alpha) * previous_transform
   ```
5. **边界修复**：轻微放大(1.02x)去除黑边

### 11.3 使用方法

**基础使用**：
```bash
# 启用防抖
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output stabilized.mp4 \
  --resize 720 \
  --enable-stabilization \
  --stab-alpha 0.3 \
  --enable-trace \
  --max-frames 200
```

**一键启动脚本（推荐）**：
```bash
# 启动RTSP流并运行追踪（自动防抖）
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.3
#                           ↑FPS ↑帧数 ↑输出  ↑轨迹 ↑bbox ↑防抖 ↑系数
#                                          长度  平滑  开启

# 禁用防抖
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 0
```

**旧版启动脚本**（假设RTSP流已启动）：
```bash
./run_tracking_with_trace.sh 200 output.mp4 60 0.2 1 0.3
#                            ↑帧数 ↑输出  ↑轨迹 ↑bbox ↑防抖 ↑系数
```

### 11.4 参数配置

| 参数 | 说明 | 默认值 | 推荐值 |
|------|------|--------|--------|
| `--enable-stabilization` | 启用视频防抖 | false | 根据场景 |
| `--stab-alpha` | 防抖平滑系数(0-1) | 0.3 | 0.2-0.4 |

**平滑系数说明**：
- **0.1**: 极度平滑，画面非常稳定但响应较慢
- **0.2**: 很平滑，推荐用于高抖动场景
- **0.3**: ✅ 推荐值，平滑与响应的最佳平衡
- **0.4**: 适中，快速响应，轻微抖动
- **0.5+**: 响应快但防抖效果减弱

### 11.5 性能影响

| 配置 | FPS | 变化 | 说明 |
|------|-----|------|------|
| 基准（无防抖） | ~15 FPS | - | 720p + trace |
| 启用防抖 (alpha=0.3) | ~11-12 FPS | -20% | 轻微性能影响 |
| 启用防抖 (alpha=0.2) | ~11 FPS | -27% | 更平滑，略慢 |

**额外计算开销**：
- 特征点提取：~2ms/帧
- 光流计算：~3ms/帧
- 仿射变换：<1ms/帧
- **总计**：约5-10ms/帧

### 11.6 使用场景

**推荐启用防抖**：
- ✅ 手持相机拍摄
- ✅ 无固定支架的监控
- ✅ 移动平台（车载、无人机等）
- ✅ 环境震动明显
- ✅ 输入视频有明显抖动

**可以不启用防抖**：
- ✅ 固定支架的监控相机
- ✅ 画面已经很稳定
- ✅ 追求最高FPS性能
- ✅ 目标高速运动（防抖可能引入轻微延迟）

### 11.7 效果对比

| 场景 | 不启用防抖 | 启用防抖 |
|------|-----------|---------|
| 静态相机 | ✅ 正常 | ✅ 更稳定 |
| 轻微抖动 | ⚠️ 可见抖动 | ✅ 稳定 |
| 中度抖动 | ❌ 明显抖动 | ✅ 明显改善 |
| 高速运动 | ✅ 正常 | ⚠️ 可能有轻微拖影 |

### 11.8 故障排查

**问题1：防抖后画面有黑边**
- 原因：边界修复系数不足
- 解决：增大代码中的 `scale` 值（1.02 → 1.03-1.04）

**问题2：防抖后画面模糊**
- 原因：平滑系数太小，过度平滑
- 解决：增大 `--stab-alpha`（如从0.2改为0.4）

**问题3：防抖效果不明显**
- 原因：平滑系数太大
- 解决：减小 `--stab-alpha`（如从0.5改为0.3）

**问题4：特征点不足警告**
- 原因：画面纹理较少（如纯色墙面）
- 解决：调整相机角度包含更多纹理，或禁用防抖

### 11.9 完整示例

**示例1：标准追踪 + 防抖**
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.3
```

**示例2：高抖动场景（更强防抖）**
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.2
```

**示例3：追求性能（禁用防抖）**
```bash
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 0
```

**示例4：手动调用（完全控制）**
```bash
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output stabilized.mp4 \
  --resize 720 \
  --enable-stabilization \
  --stab-alpha 0.25 \
  --enable-trace \
  --trace-length 60 \
  --smooth-alpha 0.2 \
  --max-frames 300
```

---

## 12. 性能评估与优化

### 12.1 检测性能

```
RF-DETR Nano 模型:
├── mAP@50: 98.95%
├── mAP@50-95: 82.34%
├── Precision: 97.44%
├── Recall: 99.12%
└── 推理速度: ~50 FPS (单GPU)
```

### 12.2 追踪性能

```
SAM2 实时追踪系统:
├── 处理速度: 15 FPS (720p, image_size=512, 无防抖)
├── 处理速度: 11-12 FPS (720p, image_size=512, 启用防抖)
├── 内存占用: ~1.8GB GPU显存
├── 追踪精度: 高（继承RF-DETR的检测精度）
└── 支持视频长度: 无限制（streaming模式）
```

### 12.3 性能优化总结

**GPU优化**:
1. ✅ 数据直接在GPU上处理（避免CPU-GPU传输）
2. ✅ 使用正确的device设置
3. ✅ bfloat16混合精度（可选，提升~3%）

**分辨率优化**:
1. ✅ 输入缩放到720p（提升~4倍）
2. ✅ SAM2 image_size=512（提升~5倍）
3. ❌ 不使用torch.compile（在视频追踪场景下会变慢）

**RTSP优化**:
1. ✅ 顺序读取所有帧（避免跳帧）
2. ✅ 输出帧率匹配处理速度
3. ✅ 降低输入流帧率（12 FPS匹配处理速度）

**防抖优化**:
1. ✅ 减少特征点数量（200→100）
2. ✅ EMA平滑算法（低计算开销）
3. ✅ 性能影响可控（~20%）

**总体提升**:
- 无防抖: 从 2.8 FPS → 15 FPS（**~5.4倍提升**）
- 启用防抖: 从 2.8 FPS → 11-12 FPS（**~4倍提升**）
- 轨迹平滑性能影响 <1%
- GPU利用率: 100%

### 12.4 关键发现

**有效的优化**:
- ✅ 降低分辨率（720p）
- ✅ 减小SAM2 image_size（512）
- ✅ GPU数据传输优化
- ✅ 顺序读取RTSP流（避免跳帧）
- ✅ 视频防抖（提升追踪稳定性）

**无效/负面的优化**:
- ❌ torch.compile（在动态输入场景下反而变慢）
- ❌ 输入分辨率对SAM2速度影响较小
- ❌ bfloat16提升有限（~3%）

---

## 13. 完整代码参考

### 13.1 项目结构

```
rfdetr_ningde/
├── dataset_split_new/          # 原始YOLO数据集
├── dataset_coco/               # 转换后的COCO数据集
├── processed_train/            # SAM2微调预处理数据
├── sam2/                       # SAM2仓库
│   ├── checkpoints/            # 模型权重
│   └── training/               # 训练脚本
├── sam2_logs/                  # SAM2微调日志
│   └── coco_finetune/
│       └── checkpoints/
│           └── checkpoint_40.pt  # 微调模型
├── RTSP/                       # RTSP服务器
│   ├── mediamtx                # RTSP服务器可执行文件
│   └── mediamtx.yml            # 配置文件
├── weights/                    # RF-DETR权重
├── scripts/                    # 辅助脚本
│   ├── dataset_convert.py      # 数据转换
│   └── log_to_tensorboard.py   # 日志转换
├── train_rfdetr.py             # RF-DETR训练
├── inference.py                # 图像推理
├── inference_video.py          # 视频推理
├── rfdetr_sam2_tracking.py     # 离线视频追踪
├── rfdetr_sam2_save_video.py   # ⭐实时追踪核心脚本（支持防抖）
├── video_stablization.py       # 视频防抖算法
├── preprocess_coco_data.py     # SAM2数据预处理
├── run_training.sh             # RF-DETR训练启动
├── run_sam2_finetune.sh        # SAM2微调启动
├── run_tracking_with_trace.sh  # 一键追踪启动（假设RTSP流已运行）
├── restart_rtsp_and_track.sh   # ⭐完整一键启动（自动重启RTSP）
└── 技术报告_RF-DETR与SAM2集成.md  # 本文档
```

### 13.2 核心脚本功能

| 脚本 | 功能 | 使用场景 |
|------|------|---------|
| `rfdetr_sam2_tracking.py` | 离线视频追踪 | 视频文件处理 |
| `rfdetr_sam2_save_video.py` | ⭐实时追踪系统（支持防抖） | RTSP流/实时处理 |
| `restart_rtsp_and_track.sh` | ⭐完整一键启动 | 自动重启RTSP并追踪 |
| `run_tracking_with_trace.sh` | 一键追踪启动 | RTSP流已运行时使用 |
| `train_rfdetr.py` | RF-DETR训练 | 模型训练 |
| `preprocess_coco_data.py` | SAM2数据预处理 | 微调准备 |
| `video_stablization.py` | 视频防抖算法 | 独立防抖处理 |

### 13.3 快速开始

```bash
# 1. 环境准备
conda create -n rf_detr python=3.10
conda activate rf_detr
pip install -r requirements.txt

# 2. SAM2安装
cd sam2 && pip install -e . && pip install -e ".[demo]"

# 3. 启动RTSP服务并运行追踪（一键完成）
./restart_rtsp_and_track.sh 12 200 output.mp4 60 0.2 1 0.3
#                           ↑FPS ↑帧数 ↑输出  ↑轨迹 ↑bbox ↑防抖 ↑系数

# 4. 查看结果
ls -lh output.mp4 output_h264.mp4
```

**或者手动启动（分步骤）**：
```bash
# 3. 启动RTSP服务
cd RTSP && ./mediamtx > mediamtx.log 2>&1 &

# 4. 推送输入流（12 FPS匹配处理速度）
ffmpeg -re -stream_loop -1 -i dataset/example_10s.mp4 \
  -r 12 -c:v libx264 -preset veryfast \
  -f rtsp rtsp://127.0.0.1:8554/live &

# 5. 运行追踪（带轨迹可视化 + 防抖）
./run_tracking_with_trace.sh 200 output.mp4 60 0.2 1 0.3

# 6. 转换为H.264格式（可选，自动完成）
ffmpeg -i output.mp4 -c:v libx264 -preset fast -crf 18 \
  -pix_fmt yuv420p output_h264.mp4 -y
```

### 13.4 参数配置建议

**基础追踪（无防抖）**:
```bash
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output fast.mp4 \
  --resize 720 \
  --max-frames 300
```

**轨迹可视化 + 防抖**:
```bash
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input rtsp://127.0.0.1:8554/live \
  --output traced_stabilized.mp4 \
  --resize 720 \
  --enable-trace \
  --trace-length 60 \
  --smooth-alpha 0.2 \
  --enable-stabilization \
  --stab-alpha 0.3
```

**高精度追踪（本地文件）**:
```bash
CUDA_VISIBLE_DEVICES=2 python rfdetr_sam2_save_video.py \
  --input dataset/video.mp4 \
  --output high_quality.mp4 \
  --threshold 0.3 \
  --enable-trace
```

## 12. 视频流处理服务

### 12.1 服务概述

将RF-DETR、SAM2和防抖算法部署为HTTP服务，支持实时视频流处理和远程调用。

**架构**:
```
RTSP流/本地视频 → Flask服务 → HTTP视频流输出
                  ├─ 分辨率调整 (720p/1080p)
                  ├─ 视频防抖 (可选)
                  ├─ YOLO目标检测
                  └─ SAM2实例分割追踪
```

### 12.2 快速开始

#### 启动服务

```bash
# 1. 启动 mediamtx (RTSP服务器) - 只需启动一次
cd RTSP
./mediamtx &

# 2. 启动 ffmpeg 推流 - ffmpeg会持续推流
ffmpeg -re -stream_loop -1 \
  -i video.mp4 \
  -r 12 -f rtsp rtsp://127.0.0.1:8554/live &

# 3. 启动视频处理服务
./start_service.sh

# 4. 启动视频流处理
curl -X POST http://localhost:5000/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://127.0.0.1:8554/live",
    "resolution": "720p",
    "enable_stabilization": true
  }'

# 5. 浏览器查看
# http://localhost:5000/video_feed
```

### 12.3 API端点

#### 健康检查
```bash
GET /health
响应: {"status": "ok", "running": false}
```

#### 启动流处理
```bash
POST /start
请求体:
{
  "rtsp_url": "rtsp://127.0.0.1:8554/live",  # 或本地文件路径
  "resolution": "720p",                       # 或 "1080p"
  "enable_stabilization": true                # 是否启用防抖
}
响应: {"success": true, "message": "Stream started: 1280x720"}
```

#### 停止流处理
```bash
POST /stop
响应: {"success": true, "message": "Stream stopped"}
```

#### 获取处理后的视频流
```bash
GET /video_feed
返回: MJPEG视频流
```

### 12.4 输入源配置

服务支持多种输入源：

```bash
# RTSP流
"rtsp_url": "rtsp://127.0.0.1:8554/live"

# 本地视频文件
"rtsp_url": "/path/to/video.mp4"

# 网络视频
"rtsp_url": "http://example.com/video.mp4"

# 摄像头
"rtsp_url": "0"  # 默认摄像头
```

### 12.5 分辨率配置

```bash
# 720p (推荐，速度快)
"resolution": "720p"  # 输出 1280x720

# 1080p (精度高)
"resolution": "1080p"  # 输出 1920x1080
```

### 12.6 防抖配置

```bash
# 启用防抖
"enable_stabilization": true

# 禁用防抖
"enable_stabilization": false
```

### 12.7 性能指标

#### 双线程架构优化 (v4.1)

**优化前 (单线程)**:
- 读取和处理串行执行
- 1080p处理速度: 5.85 FPS
- 读取阻塞处理,GPU利用率低

**优化后 (双线程)**:
- 读取线程和处理线程并行
- 1080p读取速度: 9.76 FPS
- 1080p处理速度: 9.29 FPS
- **性能提升: 59%**

#### 性能对比表

| 配置 | 分辨率 | 读取FPS | 处理FPS | SAM2耗时 | 内存占用 |
|------|--------|---------|---------|----------|----------|
| 1080p 无防抖 | 1920x1080 | 9.76 | 9.29 | 101ms | ~1.8GB |
| 720p 无防抖 | 1280x720 | ~15 | ~15 | ~65ms | ~1.5GB |
| 720p + 防抖 | 1280x720 | ~15 | ~12 | ~65ms | ~1.5GB |

#### 关键优化

1. **双线程分离**: 读取和处理独立运行,互不阻塞
2. **队列缓冲**: 10帧读取队列,30帧输出队列
3. **帧率控制**: 输出端固定9 FPS,播放流畅
4. **无效检测过滤**: 防止轨迹线画到左上角

### 12.9 RTSP流配置

#### 启动RTSP服务器
```bash
cd RTSP
./mediamtx &
```

#### 推送视频流
```bash
# 12 FPS (推荐)
ffmpeg -re -stream_loop -1 \
  -i video.mp4 \
  -r 12 -c:v libx264 -preset veryfast \
  -f rtsp rtsp://127.0.0.1:8554/live

# 6 FPS (更稳定)
ffmpeg -re -stream_loop -1 \
  -i video.mp4 \
  -r 6 -c:v libx264 -preset veryfast \
  -f rtsp rtsp://127.0.0.1:8554/live
```

### 12.10 故障排查

**服务无法访问**:
```bash
# 检查服务状态
ps aux | grep video_processing_service.py

# 检查端口
netstat -tlnp | grep 5000

# 使用no_proxy
no_proxy=localhost curl http://localhost:5000/health
```

**跳帧问题**:
- 降低RTSP输入帧率（12 → 6 FPS）
- 禁用防抖
- 使用720p分辨率

**代理问题**:
```bash
# 配置环境变量
export no_proxy="localhost,127.0.0.1"
```

---

## 13. 参考资源

- **RF-DETR**: https://github.com/roboflow/rf-detr
- **SAM2**: https://github.com/facebookresearch/sam2
- **Supervision**: https://supervision.roboflow.com/
- **MediaMTX**: https://github.com/bluenviron/mediamtx
- **COCO格式**: https://cocodataset.org/#format-data
- **Flask**: https://flask.palletsprojects.com/

---

## 总结

本技术报告详细记录了从数据标注、环境配置、模型训练到实时追踪部署的完整流程，特别是创新性地集成了 **RF-DETR** 和 **SAM2** 实现高精度、高性能的工业视觉检测与追踪系统。

**核心亮点**:
1. ✅ 高精度检测: mAP@50 = 98.95%
2. ✅ 实时追踪: 720p@15 FPS (无防抖), 720p@11-12 FPS (启用防抖)
3. ✅ 轨迹可视化: 平滑轨迹显示
4. ✅ 视频防抖: 基于光流法的实时防抖
5. ✅ HTTP服务: RESTful API，支持远程调用 ⭐ 新增
6. ✅ 完整工具链: 从标注到部署全流程
7. ✅ 生产就绪: 经过实际工业场景验证
8. ✅ 性能优化: 5倍速度提升

**技术创新**:
- 基于SAM2 CameraPredictor的真实时追踪
- 顺序读取RTSP流，避免跳帧
- GPU数据传输优化
- EMA轨迹平滑算法
- 光流法视频防抖
- 分辨率自适应缩放
- Flask HTTP服务，支持远程调用 ⭐ 新增

**适用场景**: 工业生产线、智能仓储、机器人视觉、质量检测、运动分析等

---

**文档版本**: v4.0 (新增视频流处理服务)
**最后更新**: 2024-12-16
**维护者**: RF-DETR+SAM2项目组
**新增内容**: 视频防抖功能、RTSP跳帧优化
